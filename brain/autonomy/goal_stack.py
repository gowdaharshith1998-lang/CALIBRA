"""In-memory goal stack."""

from __future__ import annotations

from .goal import Goal


class GoalStack:
    def __init__(self) -> None:
        self._goals: dict[str, Goal] = {}

    def add(self, goal: Goal) -> Goal:
        self._goals[goal.id] = goal
        return goal

    def get(self, goal_id: str) -> Goal | None:
        return self._goals.get(goal_id)

    def list(self, status: str | None = None) -> list[Goal]:
        goals = list(self._goals.values())
        if status is None:
            return goals
        return [goal for goal in goals if goal.status == status]

    def mark_status(self, goal_id: str, status: str) -> Goal:
        goal = self._goals[goal_id]
        goal.status = status
        goal.__post_init__()
        return goal

    def children(self, parent_id: str) -> list[Goal]:
        return [goal for goal in self._goals.values() if goal.parent_id == parent_id]


__all__ = ["GoalStack"]
