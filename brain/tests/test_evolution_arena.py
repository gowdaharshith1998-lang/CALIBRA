from __future__ import annotations

from brain.evolution_arena import (
    EvolutionArena,
    EvolutionCandidate,
    EvolutionEvaluator,
    EvaluationResult,
    mutate_skill_add_step,
    mutate_skill_add_validator,
    select_winner,
)
from brain.skills import Skill


def _skill(**overrides) -> Skill:
    values = {
        "id": "skill-1",
        "name": "Debug Skill",
        "description": "debug failing tests",
        "triggers": ("debug", "test"),
        "procedure": ("reproduce failure",),
        "validators": ("focused tests pass",),
        "risk": "low",
        "reliability": 0.8,
    }
    values.update(overrides)
    return Skill(**values)


def test_skill_mutation_adds_validator():
    candidate = mutate_skill_add_validator(_skill(), "full suite passes")

    assert candidate.candidate_type == "skill_variant"
    assert "full suite passes" in candidate.payload["validators"]


def test_skill_mutation_adds_step():
    candidate = mutate_skill_add_step(_skill(), "inspect logs")

    assert "inspect logs" in candidate.payload["procedure"]


def test_evaluator_scores_valid_skill_variant():
    candidate = mutate_skill_add_validator(_skill(), "full suite passes")

    result = EvolutionEvaluator().evaluate_skill_candidate(candidate)

    assert result.passed is True
    assert result.score >= 0.8


def test_invalid_candidate_fails():
    candidate = EvolutionCandidate(
        id="candidate-1",
        candidate_type="skill_variant",
        parent_id=None,
        payload={"triggers": (), "procedure": (), "validators": (), "risk": "high"},
    )

    result = EvolutionEvaluator().evaluate_skill_candidate(candidate)

    assert result.passed is False
    assert result.score < 0.5


def test_arena_selects_highest_passing_variant():
    winner = select_winner(
        [
            EvaluationResult("low", 0.4, False, ("failed",)),
            EvaluationResult("high", 0.95, True, ("passed",)),
            EvaluationResult("mid", 0.85, True, ("passed",)),
        ]
    )

    assert winner is not None
    assert winner.candidate_id == "high"

    arena = EvolutionArena()
    candidates = arena.propose_skill_variants(_skill())
    results = arena.evaluate(candidates)
    assert arena.select(results) is not None
