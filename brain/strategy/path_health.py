"""Scalar path health — detects collapsing progress (e.g. diminishing eigenvalues)."""

from __future__ import annotations

from typing import Any

from brain.strategy.goal import Goal


def path_dying(network: Any, goal: Goal) -> float:
    """Return a ``dying`` score in [0, 1]; higher means more stalled/collapsed."""
    _ = goal
    seq: list[float] = getattr(network, "_eigen_progress", [])
    if len(seq) < 2:
        return 0.0
    first, last = seq[0], seq[-1]
    if first <= 0:
        return 0.5
    ratio = last / first
    return max(0.0, min(1.0, 1.0 - ratio))
