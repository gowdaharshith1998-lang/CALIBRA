"""Convert teacher traces into structured SKILL.md-style artifacts."""

from __future__ import annotations

from uuid import uuid4

from .skill_file import SkillFile
from .teacher_trace import TeacherTrace


def _safe_markdown_lines(text: str, fallback: str = "") -> str:
    value = (text or "").strip()
    return value if value else fallback


def generate_skill(trace: TeacherTrace) -> SkillFile:
    task = trace.task.strip() or "General skill"
    safe_name = task.title()

    tests = tuple(sorted(set(trace.tests))) or (f"validate_{trace.id}",)

    steps = (
        "1. Read task constraints and decide required checks.\n"
        "2. Retrieve evidence-backed memory and any matching skill notes.\n"
        "3. Produce a constrained answer with explicit refusal when evidence is missing."
    )

    mistakes = (
        "Skipping required evidence references.",
        "Ignoring approval or policy requirements. ",
        "Returning unsupported statements when confidence is weak.",
    )

    markdown = (
        f"# {safe_name}\n\n"
        "## When to Use\n"
        f"{_safe_markdown_lines(task, 'General procedural assistance.')}\n\n"
        "## Core Strategy\n"
        f"{_safe_markdown_lines(trace.reasoning_summary, 'Follow a structured evidence-first workflow.')}\n"
        "- Use graph memory as primary context.\n"
        "- Refuse or label uncertainty when evidence is weak.\n\n"
        "## Step-by-Step Procedure\n"
        f"{steps}\n\n"
        "## Common Mistakes\n"
        f"- {' - '.join(mistakes) if mistakes else 'None'}\n\n"
        "## Verification Checklist\n"
        f"- {','.join(trace.success_criteria) if trace.success_criteria else 'No criteria provided.'}\n"
        "## Examples\n"
        f"Input: {trace.input}\nOutput: {trace.output}\n\n"
        "## Tests\n"
        f"- {'\n- '.join(tests)}\n"
    )

    return SkillFile(
        id=f"skill-{uuid4().hex[:12]}",
        name=safe_name,
        description=_safe_markdown_lines(trace.reasoning_summary, "Auto-generated skill."),
        task_type="procedural",
        markdown=markdown,
        tests=tests,
        source_trace_ids=(trace.id,),
    )
