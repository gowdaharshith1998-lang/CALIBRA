"""Run report model for reasoning amplifier."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class AmplifierRunReport:
    query: str
    draft_answer: str | None
    verified_answer: str
    used_facts: tuple[str, ...]
    used_skills: tuple[str, ...]
    unsupported_claims: tuple[str, ...]
    confidence: float
    abstained: bool
    reason: str | None
    generated_at: datetime

    def __init__(
        self,
        *,
        query: str,
        draft_answer: str | None,
        verified_answer: str,
        used_facts: tuple[str, ...],
        used_skills: tuple[str, ...],
        unsupported_claims: tuple[str, ...],
        confidence: float,
        abstained: bool,
        reason: str | None,
        generated_at: datetime | None = None,
    ) -> None:
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "draft_answer", draft_answer)
        object.__setattr__(self, "verified_answer", verified_answer)
        object.__setattr__(self, "used_facts", tuple(used_facts))
        object.__setattr__(self, "used_skills", tuple(used_skills))
        object.__setattr__(self, "unsupported_claims", tuple(unsupported_claims))
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "abstained", abstained)
        object.__setattr__(self, "reason", reason)
        ts = datetime.now(timezone.utc) if generated_at is None else generated_at
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "generated_at", ts)
