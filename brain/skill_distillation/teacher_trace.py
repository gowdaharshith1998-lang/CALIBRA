"""Teacher trace artifacts used for deterministic skill distillation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class TeacherTrace:
    id: str
    task: str
    teacher_model: str
    input: str
    reasoning_summary: str
    output: str
    success_criteria: tuple[str, ...]
    tests: tuple[str, ...]
    created_at: datetime

    def __init__(
        self,
        *,
        id: str,
        task: str,
        teacher_model: str,
        input: str,
        reasoning_summary: str,
        output: str,
        success_criteria: tuple[str, ...] = (),
        tests: tuple[str, ...] = (),
        created_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "id", id)
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "teacher_model", teacher_model)
        object.__setattr__(self, "input", input)
        object.__setattr__(self, "reasoning_summary", reasoning_summary)
        object.__setattr__(self, "output", output)
        object.__setattr__(self, "success_criteria", tuple(success_criteria))
        object.__setattr__(self, "tests", tuple(tests))
        timestamp = datetime.now(timezone.utc) if created_at is None else created_at
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "created_at", timestamp)
