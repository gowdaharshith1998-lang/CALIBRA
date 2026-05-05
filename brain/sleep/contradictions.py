"""Append-only contradiction log — replay disputes are logged, never auto-applied."""

from __future__ import annotations

import json
import threading
from pathlib import Path


class ContradictionQueue:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps(record, default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
