"""Safe evolution arena orchestration."""

from __future__ import annotations

from brain.skills import Skill

from .candidate import EvolutionCandidate
from .evaluator import EvaluationResult, EvolutionEvaluator
from .mutation import (
    mutate_skill_add_step,
    mutate_skill_add_validator,
    mutate_skill_lower_risk_if_validated,
)
from .selection import select_winner


class EvolutionArena:
    def __init__(self, evaluator: EvolutionEvaluator | None = None) -> None:
        self.evaluator = evaluator or EvolutionEvaluator()

    def propose_skill_variants(self, skill: Skill) -> list[EvolutionCandidate]:
        return [
            mutate_skill_add_validator(skill, "focused tests pass"),
            mutate_skill_add_step(skill, "record verification evidence"),
            mutate_skill_lower_risk_if_validated(skill),
        ]

    def evaluate(
        self, candidates: list[EvolutionCandidate]
    ) -> list[EvaluationResult]:
        return [self.evaluator.evaluate_skill_candidate(candidate) for candidate in candidates]

    def select(self, results: list[EvaluationResult]) -> EvaluationResult | None:
        return select_winner(results)


__all__ = ["EvolutionArena"]
