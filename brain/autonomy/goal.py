"""Goal model for plan-only missions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal, get_args


GoalStatus = Literal["open", "in_progress", "blocked", "complete", "failed", "cancelled"]
GoalPriority = Literal["low", "medium", "high", "urgent"]

_STATUSES = set(get_args(GoalStatus))
_PRIORITIES = set(get_args(GoalPriority))


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class Goal:
    id: str
    title: str
    description: str
    priority: str = "medium"
    status: str = "open"
    parent_id: str | None = None
    success_condition: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Goal.id must be non-empty")
        if not self.title.strip():
            raise ValueError("Goal.title must be non-empty")
        if not self.description.strip():
            raise ValueError("Goal.description must be non-empty")
        if self.priority not in _PRIORITIES:
            raise ValueError(f"invalid goal priority: {self.priority!r}")
        if self.status not in _STATUSES:
            raise ValueError(f"invalid goal status: {self.status!r}")
        self.created_at = _utc(self.created_at)


__all__ = ["Goal", "GoalPriority", "GoalStatus"]
