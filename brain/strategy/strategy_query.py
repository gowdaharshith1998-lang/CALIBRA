"""Compose tractability, cost, path health, and affect into a recommendation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from brain.strategy.cost import estimate_cost
from brain.strategy.goal import Goal
from brain.strategy.path_health import path_dying
from brain.strategy.tractability import predict_tractability

Action = Literal["do", "dont", "wait", "pivot"]


@dataclass(frozen=True, slots=True)
class Recommendation:
    goal_id: str
    action: Action
    score: float
    tractability: float
    cost: float
    path_health: float
    reasoning: str


def strategy_query(network: Any, goal: Goal) -> Recommendation:
    """Return an advisory recommendation only — does not mutate network state."""
    t = predict_tractability(network, goal)
    c = estimate_cost(network, goal)
    h = path_dying(network, goal)

    valence_mag = 0.5
    arousal = 0.5
    if hasattr(network, "affect"):
        aff = network.affect.get(goal.id)
        # Neutral default (0,0) still yields product 0 — treat as "unknown"
        if network.affect.has_tag(goal.id):
            valence_mag = abs(aff.valence)
            arousal = aff.arousal
        else:
            valence_mag = 0.5
            arousal = 0.5

    score = (valence_mag * arousal * t) / max(c * (1.0 + h), 0.01)

    if score > 0.6:
        action: Action = "do"
    elif score < 0.1:
        action = "dont"
    elif h > 0.7:
        action = "pivot"
    else:
        action = "wait"

    return Recommendation(
        goal_id=goal.id,
        action=action,
        score=score,
        tractability=t,
        cost=c,
        path_health=h,
        reasoning=(
            f"valence={valence_mag:.2f}, arousal={arousal:.2f}, "
            f"tractability={t:.2f}, cost={c:.2f}, dying={h:.2f}"
        ),
    )
