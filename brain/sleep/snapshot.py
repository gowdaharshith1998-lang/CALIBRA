"""Working-memory snapshot persistence (crash recovery between sessions)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brain.working_memory.store import WorkingMemory


def snapshot_path(global_dir: Path) -> Path:
    return Path(global_dir) / "wm_snapshot.json"


def save_wm_snapshot(wm: WorkingMemory, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = wm.export_items_snapshot()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, default=str)


def load_wm_snapshot(wm: WorkingMemory | None, path: Path) -> int:
    if wm is None or not path.exists():
        return 0
    raw = json.loads(path.read_text(encoding="utf-8"))
    data = raw if isinstance(raw, list) else []
    wm.import_items_snapshot(data)
    return len(data)
