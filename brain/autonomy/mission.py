"""Mission plan aggregate."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .action import PlannedAction
from .goal import Goal


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class Mission:
    id: str
    root_goal: Goal
    goals: tuple[Goal, ...]
    planned_actions: tuple[PlannedAction, ...]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Mission.id must be non-empty")
        self.goals = tuple(self.goals)
        self.planned_actions = tuple(self.planned_actions)
        self.created_at = _utc(self.created_at)


__all__ = ["Mission"]
