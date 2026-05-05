"""Episode record (Phase 5.12)."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class Episode:
    episode_id: str
    scope: str
    summary: str
    start_at: float
    end_at: float
    observation_count: int
    related_belief_ids: list[str]
    raw_observations: list[str]
    metadata: Optional[dict] = None


class EpisodeStore:
    """SQLite-backed episodic log."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sql = (Path(__file__).with_name("schema.sql")).read_text()
        conn = sqlite3.connect(str(self.path))
        try:
            conn.executescript(sql)
            conn.commit()
        finally:
            conn.close()

    def insert(self, ep: Episode) -> None:
        conn = sqlite3.connect(str(self.path))
        try:
            conn.execute(
                """INSERT OR REPLACE INTO episodes (
                    episode_id, scope, summary, start_at, end_at,
                    observation_count, related_belief_ids, raw_observations, metadata
                ) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    ep.episode_id,
                    ep.scope,
                    ep.summary,
                    ep.start_at,
                    ep.end_at,
                    ep.observation_count,
                    json.dumps(ep.related_belief_ids),
                    json.dumps(ep.raw_observations),
                    json.dumps(ep.metadata) if ep.metadata is not None else None,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def list_since(self, scope: str, since: float, limit: int = 50) -> list[Episode]:
        conn = sqlite3.connect(str(self.path))
        try:
            cur = conn.execute(
                "SELECT * FROM episodes WHERE scope = ? AND start_at >= ? ORDER BY start_at DESC LIMIT ?",
                (scope, since, limit),
            )
            rows = cur.fetchall()
        finally:
            conn.close()
        return [self._row_to_ep(r) for r in rows]

    def recall_substring(self, scope: str, query: str, limit: int = 20) -> list[Episode]:
        conn = sqlite3.connect(str(self.path))
        try:
            cur = conn.execute(
                """SELECT * FROM episodes WHERE scope = ? AND summary LIKE ?
                ORDER BY start_at DESC LIMIT ?""",
                (scope, f"%{query}%", limit),
            )
            rows = cur.fetchall()
        finally:
            conn.close()
        return [self._row_to_ep(r) for r in rows]

    @staticmethod
    def _row_to_ep(row: tuple) -> Episode:
        return Episode(
            episode_id=row[0],
            scope=row[1],
            summary=row[2],
            start_at=row[3],
            end_at=row[4],
            observation_count=row[5],
            related_belief_ids=json.loads(row[6]),
            raw_observations=json.loads(row[7]),
            metadata=json.loads(row[8]) if row[8] else None,
        )


def new_episode_id() -> str:
    return str(uuid.uuid4())
