"""Report emitted by distillation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class SkillDistillationReport:
    trace_id: str
    generated_skill_id: str
    baseline_score: float
    skill_score: float
    improvement: float
    generated_at: datetime

    def __init__(
        self,
        *,
        trace_id: str,
        generated_skill_id: str,
        baseline_score: float,
        skill_score: float,
        improvement: float,
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "trace_id", trace_id)
        object.__setattr__(self, "generated_skill_id", generated_skill_id)
        object.__setattr__(self, "baseline_score", baseline_score)
        object.__setattr__(self, "skill_score", skill_score)
        object.__setattr__(self, "improvement", improvement)
        timestamp = datetime.now(timezone.utc) if generated_at is None else generated_at
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", timestamp)
