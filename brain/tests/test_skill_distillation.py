"""Phase 32 skill distillation coverage."""

from __future__ import annotations

from brain.skill_distillation import (
    SkillRegistry,
    TeacherTrace,
    generate_skill,
    refine_skill,
)
from brain.skill_distillation.skill_evaluator import evaluate_student_with_skill


def test_teacher_trace_converts_to_required_skill_sections():
    trace = TeacherTrace(
        id="trace-31",
        task="summarize a safety policy",
        teacher_model="expert",
        input="Explain refusal behavior when evidence is weak.",
        reasoning_summary="Keep evidence-first and default to refusal.",
        output="A safe response with uncertainty handling.",
        success_criteria=(
            "include_source_links",
            "state_uncertainty",
        ),
        tests=("test_refusal",),
    )

    skill = generate_skill(trace)

    assert skill.name == "Summarize A Safety Policy"
    assert "## When to Use" in skill.markdown
    assert "## Core Strategy" in skill.markdown
    assert "## Step-by-Step Procedure" in skill.markdown
    assert "## Common Mistakes" in skill.markdown
    assert "## Verification Checklist" in skill.markdown
    assert "## Examples" in skill.markdown
    assert "## Tests" in skill.markdown
    assert skill.source_trace_ids == (trace.id,)


def test_student_eval_compares_with_and_without_skill():
    trace = TeacherTrace(
        id="trace-32",
        task="synthesize a summary from graph memory",
        teacher_model="expert",
        input="input",
        reasoning_summary="Use explicit evidence references.",
        output="output",
        success_criteria=("grounded",),
        tests=("test_grounded",),
    )
    skill = generate_skill(trace)
    report = evaluate_student_with_skill("smollm2", "synthesize a summary from graph memory", skill)

    assert report.student_model_id == "smollm2"
    assert report.task == "synthesize a summary from graph memory"
    assert report.baseline_score >= 0.0
    assert report.skill_score >= 0.0
    assert report.improvement == report.skill_score - report.baseline_score


def test_failed_skill_eval_adds_refinement_note(monkeypatch):
    def _fixed_with_skill(self, task: str, *, with_skill: str | None = None) -> str:
        if with_skill:
            return "weak answer"
        return "weak answer"

    # Monkeypatching avoids any external teacher model calls and keeps output stable.
    monkeypatch.setattr(
        "brain.skill_distillation.student_runner.StudentRunner.run", _fixed_with_skill
    )

    trace = TeacherTrace(
        id="trace-33",
        task="repair unsupported answer",
        teacher_model="expert",
        input="input",
        reasoning_summary="Use local references.",
        output="output",
        success_criteria=("none",),
        tests=("test_a",),
    )
    skill = generate_skill(trace)
    report = evaluate_student_with_skill("smollm2", "repair unsupported answer", skill)
    assert report.failure_reasons

    refined = refine_skill(skill, report)
    assert "## Auto Refine" in refined.markdown


def test_skill_registry_save_and_load_roundtrip(tmp_path):
    registry_path = tmp_path / "skills"
    trace = TeacherTrace(
        id="trace-34",
        task="extract key constraints",
        teacher_model="expert",
        input="input",
        reasoning_summary="Parse task constraints first.",
        output="output",
        success_criteria=("constraints",),
        tests=("test_constraints",),
    )
    skill = generate_skill(trace)

    registry = SkillRegistry(storage_path=str(registry_path))
    registered_id = registry.register(skill)
    registry.save()

    assert (registry_path / f"{registered_id}.md").exists()
    assert (registry_path / f"{registered_id}.json").exists()

    loaded = SkillRegistry(storage_path=str(registry_path))
    restored = loaded.load()
    assert any(item.id == registered_id for item in restored)
