"""Report for one skill-aware run."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class SkillUseReport:
    query: str
    selected_skills: tuple[str, ...]
    context_tokens_estimate: int
    answer: str
    verifier_result: object | None
    generated_at: datetime

    def __init__(
        self,
        *,
        query: str,
        selected_skills: tuple[str, ...],
        context_tokens_estimate: int,
        answer: str,
        verifier_result: object | None,
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "selected_skills", tuple(selected_skills))
        object.__setattr__(self, "context_tokens_estimate", context_tokens_estimate)
        object.__setattr__(self, "answer", answer)
        object.__setattr__(self, "verifier_result", verifier_result)
        ts = datetime.now(timezone.utc) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", ts)
