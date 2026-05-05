from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from brain.metacognition.meta_belief import MetaBelief, MetaPredictionRecord


def _record_from_dict(d: dict[str, Any]) -> MetaPredictionRecord:
    return MetaPredictionRecord(
        timestamp=float(d["timestamp"]),
        state=d["state"],
        confidence=float(d["confidence"]),
        outcome=d.get("outcome", "pending"),
    )


def _meta_from_dict(d: dict[str, Any]) -> MetaBelief:
    return MetaBelief(
        target_belief_id=str(d["target_belief_id"]),
        track=[_record_from_dict(x) for x in d.get("track", [])],
    )


class MetaStore:
    """
    JSON persistence for MetaBelief objects (Phase 5.25).

    This is intentionally simple: one file, atomic replace, no migrations yet.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def load_all(self) -> dict[str, MetaBelief]:
        if not self.path.exists():
            return {}
        raw = self.path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("MetaStore file must be a JSON object")
        return {k: _meta_from_dict(v) for k, v in data.items()}

    def save_all(self, beliefs: dict[str, MetaBelief]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: asdict(v) for k, v in beliefs.items()}
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        fd, tmp = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=self.path.name + ".",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, self.path)
        finally:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass

    def get(self, belief_id: str) -> MetaBelief:
        all_b = self.load_all()
        return all_b.get(belief_id, MetaBelief(target_belief_id=belief_id))

    def upsert(self, meta: MetaBelief) -> None:
        all_b = self.load_all()
        all_b[meta.target_belief_id] = meta
        self.save_all(all_b)
