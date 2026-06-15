"""Plan-only skill execution abstractions."""

from __future__ import annotations

from dataclasses import dataclass

from .skill import Skill


@dataclass(frozen=True)
class SkillExecutionPlan:
    skill_id: str
    query: str
    steps: tuple[str, ...]
    validators: tuple[str, ...]
    requires_llm: bool
    requires_human_review: bool
    reason: str


class SkillExecutor:
    def plan(self, skill: Skill, query: str) -> SkillExecutionPlan:
        # Execution itself is intentionally disabled in this phase.
        requires_human = (
            skill.risk == "high"
            or skill.execution_mode == "manual_review"
            or skill.stage == "candidate"
        )
        requires_llm = not (skill.stage == "reflex" and skill.risk == "low")
        if skill.execution_mode == "safe_auto" and skill.risk == "low" and skill.stage == "reflex":
            requires_llm = False

        return SkillExecutionPlan(
            skill_id=skill.id,
            query=query,
            steps=skill.procedure,
            validators=skill.validators,
            requires_llm=requires_llm,
            requires_human_review=requires_human,
            reason=(
                f"skill stage={skill.stage}, risk={skill.risk}, "
                f"execution_mode={skill.execution_mode}"
            ),
        )


__all__ = ["SkillExecutionPlan", "SkillExecutor"]
