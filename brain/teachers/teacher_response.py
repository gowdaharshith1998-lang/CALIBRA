"""Teacher responses captured by the council."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class TeacherResponse:
    id: str
    teacher_id: str
    task_id: str
    output_text: str
    confidence: float
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("TeacherResponse.id must be non-empty")
        if not self.teacher_id.strip():
            raise ValueError("TeacherResponse.teacher_id must be non-empty")
        if not self.task_id.strip():
            raise ValueError("TeacherResponse.task_id must be non-empty")
        if not self.output_text.strip():
            raise ValueError("TeacherResponse.output_text must be non-empty")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("TeacherResponse.confidence must be in [0, 1]")
        if self.created_at.tzinfo is None:
            self.created_at = self.created_at.replace(tzinfo=timezone.utc)
        else:
            self.created_at = self.created_at.astimezone(timezone.utc)
