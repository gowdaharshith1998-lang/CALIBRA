"""Very simple cost estimate from observed phase durations on the network."""

from __future__ import annotations

from typing import Any

from brain.strategy.goal import Goal


def estimate_cost(network: Any, goal: Goal) -> float:
    """Mean duration with a floor — ``goal`` reserved for future tag-based costs."""
    _ = goal
    durs: list[float] = getattr(network, "_phase_durations", [])
    if not durs:
        return 1.0
    return max(sum(durs) / len(durs), 0.01)
