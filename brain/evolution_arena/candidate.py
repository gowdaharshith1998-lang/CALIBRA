"""Evolution candidate model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


_CANDIDATE_TYPES = {
    "skill_variant",
    "planner_variant",
    "prompt_variant",
    "policy_variant",
}


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class EvolutionCandidate:
    id: str
    candidate_type: str
    parent_id: str | None
    payload: dict
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("EvolutionCandidate.id must be non-empty")
        if self.candidate_type not in _CANDIDATE_TYPES:
            raise ValueError(f"invalid candidate_type: {self.candidate_type!r}")
        self.created_at = _utc(self.created_at)


__all__ = ["EvolutionCandidate"]
