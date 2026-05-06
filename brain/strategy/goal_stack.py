"""Priority ordering over goals using valence × arousal from an affect registry."""

from __future__ import annotations

from typing import Optional

from brain.affect.registry import AffectRegistry
from brain.strategy.goal import Goal


class GoalStack:
    """Explicit stack/list with prioritization by affect-derived urgency."""

    def __init__(self) -> None:
        self._goals: list[Goal] = []

    def push(self, goal: Goal) -> None:
        self._goals.append(goal)

    def pop(self) -> Optional[Goal]:
        return self._goals.pop() if self._goals else None

    def prioritized(self, affect: AffectRegistry) -> list[Goal]:
        """Highest valence×arousal first (explicit tags win over neutral defaults)."""

        def key(g: Goal) -> float:
            tag = affect.get(g.id)
            return abs(tag.valence) * tag.arousal

        return sorted(self._goals, key=key, reverse=True)

    def __len__(self) -> int:
        return len(self._goals)
