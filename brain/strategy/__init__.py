"""Heuristic strategy layer — which goal is worth pursuing (recommendation-only).

No autonomous side effects; outputs are advisories for external orchestration.

References:
- EU AI Act (2024) — risk tiering for "autonomous" systems; this module
  intentionally performs ranking only (no direct actuation).
- Gigerenzer & Todd (1999). *Simple Heuristics That Make Us Smart.* —
  fast-and-frugal heuristics as an alternative to full optimization.
"""

from brain.strategy.goal import Goal
from brain.strategy.goal_stack import GoalStack
from brain.strategy.strategy_query import Action, Recommendation, strategy_query

__all__ = ["Goal", "GoalStack", "Action", "Recommendation", "strategy_query"]
