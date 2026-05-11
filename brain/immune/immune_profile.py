"""Model-level immune profile for a graph node."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import get_args

from .immune_state import ImmuneState


_SEVERITY = {
    "trusted": 0,
    "repaired": 1,
    "watched": 2,
    "contested": 3,
    "deprecated": 4,
    "quarantined": 5,
}


_ALLOWED_STATES = set(get_args(ImmuneState))


def _coerce_timestamp(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _dedupe(texts: tuple[str, ...]) -> tuple[str, ...]:
    seen: list[str] = []
    for item in texts:
        if item not in seen:
            seen.append(item)
    return tuple(seen)


@dataclass
class ImmuneProfile:
    node_id: str
    state: str
    risk_score: float
    reasons: tuple[str, ...]
    reviewed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id.strip():
            raise ValueError("ImmuneProfile.node_id must be non-empty")
        if self.state not in _ALLOWED_STATES:
            raise ValueError(f"invalid immune state: {self.state!r}")
        if not (0.0 <= self.risk_score <= 1.0):
            raise ValueError("risk_score must be in [0, 1]")
        self.reviewed_at = _coerce_timestamp(self.reviewed_at)
        self.reasons = _dedupe(tuple(str(r).strip() for r in self.reasons if str(r).strip()))


def merge_profiles(*profiles: ImmuneProfile) -> ImmuneProfile:
    if not profiles:
        raise ValueError("at least one profile is required")

    node_id = profiles[0].node_id
    most_severe = max(profiles, key=lambda p: _SEVERITY[p.state])
    highest_risk = max(p.risk_score for p in profiles)
    reasons = _dedupe(tuple(sum((p.reasons for p in profiles), ())))

    return ImmuneProfile(
        node_id=node_id,
        state=most_severe.state,
        risk_score=float(highest_risk),
        reasons=reasons,
        reviewed_at=max(p.reviewed_at for p in profiles),
        metadata={"merged": True, "profile_count": len(profiles)},
    )


def severity_rank(state: str) -> int:
    return _SEVERITY[state]


__all__ = ["ImmuneProfile", "merge_profiles", "severity_rank"]
