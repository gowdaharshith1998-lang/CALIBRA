"""Frequency-based tractability — Laplace-smoothed success rate per goal id."""

from __future__ import annotations

from typing import Any

from brain.strategy.goal import Goal


def predict_tractability(network: Any, goal: Goal) -> float:
    """Return success probability estimate in (0, 1); 0.5 if no history."""
    hist: list[tuple[str, bool]] = getattr(network, "_tractability_history", [])
    relevant = [success for gid, success in hist if gid == goal.id]
    if not relevant:
        return 0.5
    wins = sum(1 for s in relevant if s)
    n = len(relevant)
    return (wins + 1.0) / (n + 2.0)
