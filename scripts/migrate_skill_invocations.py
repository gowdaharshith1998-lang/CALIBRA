"""Adds skill_invocations table to the runtime SQLite database."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def migrate(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS skill_invocations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                skill_id TEXT NOT NULL,
                invoked_at_utc TEXT NOT NULL,
                duration_ms INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                error_type TEXT,
                trigger_text TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_skill_inv_skill ON skill_invocations(skill_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_skill_inv_time ON skill_invocations(invoked_at_utc DESC)"
        )
        conn.commit()
    finally:
        conn.close()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".calibra" / "calibra.sqlite"
    migrate(path)
    print(f"Migrated {path}")
