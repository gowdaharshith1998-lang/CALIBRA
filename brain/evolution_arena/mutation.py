"""Deterministic skill mutation helpers."""

from __future__ import annotations

from uuid import uuid4

from brain.skills import Skill

from .candidate import EvolutionCandidate


def _skill_payload(skill: Skill) -> dict:
    return {
        "id": skill.id,
        "name": skill.name,
        "description": skill.description,
        "triggers": skill.triggers,
        "procedure": skill.procedure,
        "validators": skill.validators,
        "risk": skill.risk,
        "reliability": skill.reliability,
        "execution_mode": skill.execution_mode,
    }


def _candidate(skill: Skill, payload: dict, mutation: str) -> EvolutionCandidate:
    return EvolutionCandidate(
        id=f"candidate-{uuid4().hex[:12]}",
        candidate_type="skill_variant",
        parent_id=skill.id,
        payload=payload,
        metadata={"mutation": mutation},
    )


def mutate_skill_add_validator(skill: Skill, validator: str) -> EvolutionCandidate:
    payload = _skill_payload(skill)
    payload["validators"] = tuple(dict.fromkeys((*skill.validators, validator)))
    return _candidate(skill, payload, "add_validator")


def mutate_skill_add_step(skill: Skill, step: str) -> EvolutionCandidate:
    payload = _skill_payload(skill)
    payload["procedure"] = tuple(dict.fromkeys((*skill.procedure, step)))
    return _candidate(skill, payload, "add_step")


def mutate_skill_lower_risk_if_validated(skill: Skill) -> EvolutionCandidate:
    payload = _skill_payload(skill)
    if skill.validators and skill.reliability >= 0.75:
        payload["risk"] = "low" if skill.risk == "medium" else skill.risk
    return _candidate(skill, payload, "lower_risk_if_validated")


__all__ = [
    "mutate_skill_add_step",
    "mutate_skill_add_validator",
    "mutate_skill_lower_risk_if_validated",
]
