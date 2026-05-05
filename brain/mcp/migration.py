"""JSON → SQLite migration hooks (Phase 5.10)."""

from __future__ import annotations

from pathlib import Path

from brain.mcp.sqlite_brain import maybe_migrate_legacy_json


def migrate_legacy_json_for_path(db_path: Path, scope: str) -> None:
    """Public entry: migrate sibling ``.json`` to ``db_path`` if needed."""
    maybe_migrate_legacy_json(db_path, scope)
