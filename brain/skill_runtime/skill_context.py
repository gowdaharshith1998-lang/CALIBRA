"""Combine selected skills and context packet facts for local model input."""

from __future__ import annotations

from .skill_loader import _SkillLike


def build_skill_context(
    skill_matches: tuple[str, ...],
    fact_text: tuple[str, ...],
    *,
    skills_by_id: dict[str, _SkillLike] | None = None,
) -> str:
    lines = ["SKILL CONTEXT:"]
    if skill_matches:
        lines.append("Selected Skills:")
        for skill_id in skill_matches:
            if skills_by_id is not None:
                skill = skills_by_id.get(skill_id)
                if skill is not None and skill.name:
                    lines.append(f"- {skill.name}")
                    if skill.markdown:
                        lines.append(f"  Procedure: {skill.markdown.splitlines()[0]}")
                else:
                    lines.append(f"- {skill_id}")
            else:
                lines.append(f"- {skill_id}")
    else:
        lines.append("No relevant skills selected.")

    lines.append("Facts:")
    if fact_text:
        lines.extend(f"- {fact}" for fact in fact_text)
    else:
        lines.append("- No memory facts available.")

    return "\n".join(lines)
