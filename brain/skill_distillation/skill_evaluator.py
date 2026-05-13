"""Student eval simulation for distilled skills."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .skill_file import SkillFile


@dataclass(frozen=True)
class SkillEvalReport:
    student_model_id: str
    task: str
    baseline_score: float
    skill_score: float
    improvement: float
    failure_reasons: tuple[str, ...]
    suggested_refinements: tuple[str, ...]
    generated_at: datetime

    @property
    def improved(self) -> bool:
        return self.improvement >= 0.0


def _token_overlap(expected: str, output: str) -> float:
    expected_tokens = tuple(tok for tok in expected.lower().split() if tok)
    if not expected_tokens:
        return 0.0
    output_lower = output.lower()
    matched = sum(1 for token in expected_tokens if token in output_lower)
    return matched / len(expected_tokens)


def _score_output(task: str, output: str, *, skill: SkillFile | None = None) -> float:
    if not task.strip():
        return 0.0

    score = 0.05
    score += 0.45 * _token_overlap(task, output)

    if "refusal" in output.lower():
        score += 0.02

    return min(1.0, score)


def evaluate_student_with_skill(
    student_model_id: str,
    task: str,
    skill: SkillFile,
) -> SkillEvalReport:
    from .student_runner import StudentRunner

    runner = StudentRunner(student_model_id)
    baseline_output = runner.run(task)
    skill_output = runner.run(task, with_skill=skill.markdown)

    baseline_score = _score_output(task, baseline_output)
    skill_score = _score_output(task, skill_output, skill=skill)
    improvement = skill_score - baseline_score

    failure_reasons: list[str] = []
    if improvement < 0.05:
        failure_reasons.append("skill did not materially improve output quality")
    if skill_score < 0.2:
        failure_reasons.append("output score is below minimal quality bar")

    suggestions: list[str] = []
    if failure_reasons:
        suggestions.extend(
            (
                "add task-specific examples",
                "clarify verification checklist",
                "tighten failure/constraint guardrails",
            )
        )

    return SkillEvalReport(
        student_model_id=student_model_id,
        task=task,
        baseline_score=baseline_score,
        skill_score=skill_score,
        improvement=improvement,
        failure_reasons=tuple(failure_reasons),
        suggested_refinements=tuple(suggestions),
        generated_at=datetime.now(timezone.utc),
    )
