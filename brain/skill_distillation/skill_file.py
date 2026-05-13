"""Persisted skill markdown package artifact."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class SkillFile:
    id: str
    name: str
    description: str
    task_type: str
    markdown: str
    tests: tuple[str, ...]
    source_trace_ids: tuple[str, ...]
    created_at: datetime

    def __init__(
        self,
        *,
        id: str,
        name: str,
        description: str,
        task_type: str,
        markdown: str,
        tests: tuple[str, ...] = (),
        source_trace_ids: tuple[str, ...] = (),
        created_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "id", id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "description", description)
        object.__setattr__(self, "task_type", task_type)
        object.__setattr__(self, "markdown", markdown)
        object.__setattr__(self, "tests", tuple(tests))
        object.__setattr__(self, "source_trace_ids", tuple(source_trace_ids))
        timestamp = datetime.now(timezone.utc) if created_at is None else created_at
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "created_at", timestamp)
