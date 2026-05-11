"""Selection helpers for evolution results."""

from __future__ import annotations

from .evaluator import EvaluationResult


def select_winner(results: list[EvaluationResult]) -> EvaluationResult | None:
    passing = [result for result in results if result.passed]
    if not passing:
        return None
    return max(passing, key=lambda result: (result.score, result.candidate_id))


__all__ = ["select_winner"]
