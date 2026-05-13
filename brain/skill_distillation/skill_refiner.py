"""Refinement pass for skill markdown artifacts."""

from __future__ import annotations

from .skill_evaluator import SkillEvalReport
from .skill_file import SkillFile


def refine_skill(skill: SkillFile, eval_report: SkillEvalReport) -> SkillFile:
    if eval_report.improved and not eval_report.failure_reasons:
        return skill

    additions = []
    if not eval_report.suggested_refinements:
        additions.append("Increase evidence checks and include at least one refusal path.")
    else:
        additions.extend(f"- {item}" for item in eval_report.suggested_refinements)

    refined = "\n".join(additions)
    patched_markdown = skill.markdown.rstrip() + "\n\n## Auto Refine\n" + refined

    return SkillFile(
        id=skill.id,
        name=skill.name,
        description=skill.description,
        task_type=skill.task_type,
        markdown=patched_markdown,
        tests=skill.tests,
        source_trace_ids=skill.source_trace_ids,
        created_at=eval_report.generated_at,
    )
