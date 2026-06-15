"""SQLite persistence for HierarchicalNetwork (Phase 5.10)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from brain.core.hierarchy import HierarchicalNetwork
from brain.memory.persistence import (
    HIERARCHY_FORMAT_VERSION,
    _dict_to_hierarchy,
    _hierarchy_to_dict,
)


def _schema_path() -> Path:
    return Path(__file__).with_name("schema.sql")


def _init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(_schema_path().read_text())


def _belief_embedding_blob(belief: Any) -> bytes | None:
    if not getattr(belief, "canonicals", None):
        return None
    if not belief.canonicals:
        return None
    emb = belief.canonicals[0].get("embedding")
    if emb is None:
        return None
    arr = np.asarray(emb, dtype=np.float16)
    return arr.tobytes()


def save_hierarchy_sqlite(h: HierarchicalNetwork, db_path: Path, scope: str) -> None:
    """Atomic replace of ``db_path`` with serialized ``h``."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = db_path.with_suffix(db_path.suffix + ".tmp")
    data = _hierarchy_to_dict(h)
    belief_dicts: list[dict] = data["beliefs"]

    conn = sqlite3.connect(str(tmp))
    try:
        _init_db(conn)
        cur = conn.cursor()
        cur.execute("DELETE FROM beliefs")
        cur.execute("DELETE FROM edges")
        cur.execute("DELETE FROM network_meta")

        for d in belief_dicts:
            name = d["name"]
            belief = h.network.beliefs[name]
            payload = json.dumps(d)
            bid = f"{scope}:{name}"
            btype = d.get("type", "Belief")
            conf = float(belief.confidence())
            rel = float(belief.reliability())
            ts = float(getattr(belief, "last_update", time.time()))
            emb = _belief_embedding_blob(belief)
            cur.execute(
                """INSERT INTO beliefs (
                    belief_id, scope, hint, belief_type, payload,
                    confidence, reliability, n_confirmed, n_contradicted,
                    n_updates, first_observed_at, last_observed_at, embedding
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    bid,
                    scope,
                    name,
                    btype,
                    payload,
                    conf,
                    rel,
                    getattr(belief, "n_confirmed", 0),
                    getattr(belief, "n_contradicted", 0),
                    getattr(belief, "n_updates", 0),
                    ts,
                    ts,
                    emb,
                ),
            )

        cur.execute(
            "INSERT INTO network_meta (id, n_propagations, levels_json, parents_json) VALUES (1, ?, ?, ?)",
            (
                data.get("n_propagations", 0),
                json.dumps(data.get("levels", {})),
                json.dumps(data.get("parents", {})),
            ),
        )

        seen: set[tuple[str, str]] = set()
        for e in data.get("edges", []):
            if len(e) != 3:
                continue
            a, b, w = e[0], e[1], float(e[2])
            key = tuple(sorted([a, b]))
            if key in seen:
                continue
            seen.add(key)
            cur.execute(
                "INSERT OR REPLACE INTO edges (src, dst, weight) VALUES (?,?,?)",
                (key[0], key[1], w),
            )

        conn.commit()
    finally:
        conn.close()
    tmp.replace(db_path)


def load_hierarchy_sqlite(db_path: Path, scope: str) -> HierarchicalNetwork:
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT payload FROM beliefs ORDER BY hint")
        belief_dicts = [json.loads(r[0]) for r in cur.fetchall()]
        cur.execute(
            "SELECT n_propagations, levels_json, parents_json FROM network_meta WHERE id = 1"
        )
        meta = cur.fetchone()
        cur.execute("SELECT src, dst, weight FROM edges")
        edge_rows = cur.fetchall()
    finally:
        conn.close()

    levels: dict = {}
    parents: dict = {}
    n_prop = 0
    if meta:
        n_prop, levels_j, parents_j = meta
        levels = json.loads(levels_j) if levels_j else {}
        parents = json.loads(parents_j) if parents_j else {}

    edges_list = [[a, b, w] for a, b, w in edge_rows]

    packed = {
        "version": HIERARCHY_FORMAT_VERSION,
        "saved_at": time.time(),
        "n_propagations": n_prop,
        "beliefs": belief_dicts,
        "edges": edges_list,
        "levels": levels,
        "parents": parents,
    }
    return _dict_to_hierarchy(packed)


def maybe_migrate_legacy_json(db_path: Path, scope: str) -> None:
    """Migrate legacy ``.json`` brain to ``db_path`` if DB is absent."""
    if db_path.exists():
        return
    legacy = db_path.with_suffix(".json")
    if not legacy.exists():
        return
    from brain.memory.persistence import load_hierarchy

    try:
        h = load_hierarchy(legacy)
    except Exception:
        return
    save_hierarchy_sqlite(h, db_path, scope)
    legacy.rename(legacy.with_suffix(".json.backup"))
