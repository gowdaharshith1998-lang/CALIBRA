"""Phase 33 skill-aware local model runtime coverage."""

from __future__ import annotations

from brain.skill_runtime import SkillLoader, run_with_skills
from brain.skill_runtime.skill_runner import run_with_skills_and_report
from brain.skill_runtime.skill_loader import _SkillLike
from brain.skill_runtime.skill_matcher import match_skill


def _skills():
    return (
        _SkillLike(
            id="skill-policy",
            name="Policy-safe automation",
            description="Use approvals, refuse unknowns, avoid unsafe actions.",
            markdown="# Policy-safe automation",
        ),
        _SkillLike(
            id="skill-graph",
            name="Graph fact synthesis",
            description="Summarize belief nodes from graph memory.",
            markdown="# Graph fact synthesis",
        ),
    )


def test_relevant_skill_selected():
    loader = SkillLoader(skills=_skills())
    matches = match_skill("apply policy-safe automation", _skills())
    assert matches
    assert matches[0].skill_id == "skill-policy"


def test_unrelated_task_returns_no_skill_match():
    loader = SkillLoader(skills=_skills())
    answer = run_with_skills("cook a meal", loader, fact_text=("Use olive oil and salt",))
    assert answer == "cook a meal"


def test_run_with_skills_includes_selected_skill_context():
    loader = SkillLoader(skills=_skills())
    result = run_with_skills_and_report(
        "How should I run policy-safe automation?",
        loader,
        fact_text=("Evidence says approvals are required.", "Unknown actions must be blocked."),
    )

    assert result.selected_skills == ("skill-policy",)
    assert "Policy-safe automation" in result.answer
    assert "Selected Skills:" in result.answer
    assert result.report.selected_skills == ("skill-policy",)
    assert result.context_tokens_estimate > 5


def test_skill_runtime_is_deterministic():
    loader = SkillLoader(skills=_skills())
    result_one = run_with_skills_and_report("How should I run policy-safe automation?", loader)
    result_two = run_with_skills_and_report("How should I run policy-safe automation?", loader)

    assert result_one.selected_skills == result_two.selected_skills
    assert result_one.answer == result_two.answer
