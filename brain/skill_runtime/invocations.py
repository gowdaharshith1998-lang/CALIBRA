"""Persistent recording of skill invocations.

Wraps skill calls with timing + outcome capture, storing results in a SQLite
table named ``skill_invocations``. Failures to record are logged to stderr
and never propagate to the caller; instrumentation must not break the chat.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Iterator


_DEFAULT_DB_PATH = Path.home() / ".calibra" / "calibra.sqlite"
_LOCK = Lock()


def default_db_path() -> Path:
    """Default location for the runtime SQLite database."""
    return _DEFAULT_DB_PATH


def _ensure_schema(conn: sqlite3.Connection) -> None:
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


@dataclass(frozen=True)
class InvocationRecord:
    skill_id: str
    invoked_at_utc: str
    duration_ms: int
    outcome: str
    error_type: str | None = None
    trigger_text: str | None = None


class SkillInvocationRecorder:
    """Append-only recorder backed by SQLite.

    The recorder is robust: any persistence failure prints to stderr but is
    swallowed so callers never break.
    """

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        _ensure_schema(conn)
        return conn

    def record(self, record: InvocationRecord) -> None:
        try:
            with _LOCK:
                conn = self._connect()
                try:
                    conn.execute(
                        """
                        INSERT INTO skill_invocations
                            (skill_id, invoked_at_utc, duration_ms, outcome, error_type, trigger_text)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.skill_id,
                            record.invoked_at_utc,
                            record.duration_ms,
                            record.outcome,
                            record.error_type,
                            record.trigger_text,
                        ),
                    )
                    conn.commit()
                finally:
                    conn.close()
        except Exception as exc:  # pragma: no cover - defensive
            print(
                f"[skill-invocations] failed to record: {exc}",
                file=sys.stderr,
                flush=True,
            )

    @contextmanager
    def time_and_record(
        self,
        skill_id: str,
        *,
        trigger_text: str | None = None,
    ) -> Iterator["_InvocationContext"]:
        """Context manager: time the block, record outcome.

        Default outcome is ``success``. If the block raises, outcome becomes
        ``error`` and ``error_type`` is the exception class name. Callers
        may set ``ctx.outcome = "blocked"`` to mark a policy rejection.
        """
        ctx = _InvocationContext()
        start = time.perf_counter()
        invoked_at = datetime.now(timezone.utc).isoformat()
        try:
            yield ctx
        except Exception as exc:
            duration_ms = int((time.perf_counter() - start) * 1000)
            self.record(
                InvocationRecord(
                    skill_id=skill_id,
                    invoked_at_utc=invoked_at,
                    duration_ms=duration_ms,
                    outcome="error",
                    error_type=type(exc).__name__,
                    trigger_text=trigger_text,
                )
            )
            raise
        else:
            duration_ms = int((time.perf_counter() - start) * 1000)
            self.record(
                InvocationRecord(
                    skill_id=skill_id,
                    invoked_at_utc=invoked_at,
                    duration_ms=duration_ms,
                    outcome=ctx.outcome,
                    error_type=ctx.error_type,
                    trigger_text=trigger_text,
                )
            )


@dataclass
class _InvocationContext:
    outcome: str = "success"
    error_type: str | None = None


def fetch_metrics(db_path: Path | str | None = None) -> dict:
    """Aggregate per-skill metrics and an overall 24h summary."""
    path = Path(db_path) if db_path is not None else default_db_path()
    if not path.exists():
        return {"skills": [], "summary": {"total_invocations_24h": 0, "overall_success_rate": None}}

    conn = sqlite3.connect(str(path))
    try:
        _ensure_schema(conn)
        cur = conn.execute(
            """
            SELECT
                skill_id,
                COUNT(*) AS total,
                SUM(CASE WHEN datetime(invoked_at_utc) >= datetime('now', '-1 day') THEN 1 ELSE 0 END) AS last_24h,
                SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS successes,
                AVG(duration_ms) AS avg_ms,
                MAX(invoked_at_utc) AS last_invoked
            FROM skill_invocations
            GROUP BY skill_id
            """
        )
        skills: list[dict] = []
        for row in cur.fetchall():
            skill_id, total, last_24h, successes, avg_ms, last_invoked = row
            success_rate = (float(successes) / float(total)) if total else None
            skills.append(
                {
                    "skill_id": skill_id,
                    "invocations_total": int(total),
                    "invocations_24h": int(last_24h or 0),
                    "success_rate": success_rate,
                    "avg_duration_ms": float(avg_ms) if avg_ms is not None else None,
                    "last_invoked_utc": last_invoked,
                }
            )

        cur = conn.execute(
            """
            SELECT
                COUNT(*) AS total_24h,
                SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS successes_24h
            FROM skill_invocations
            WHERE datetime(invoked_at_utc) >= datetime('now', '-1 day')
            """
        )
        total_24h, successes_24h = cur.fetchone()
        total_24h = int(total_24h or 0)
        overall = (float(successes_24h) / float(total_24h)) if total_24h else None
        summary = {"total_invocations_24h": total_24h, "overall_success_rate": overall}
    finally:
        conn.close()

    return {"skills": skills, "summary": summary}


__all__ = [
    "InvocationRecord",
    "SkillInvocationRecorder",
    "default_db_path",
    "fetch_metrics",
]
