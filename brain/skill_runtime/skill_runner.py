"""Execute local synthesis with selected skill context."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from .invocations import SkillInvocationRecorder
from .skill_context import build_skill_context
from .skill_loader import SkillLoader
from .skill_matcher import match_skill
from .skill_use_report import SkillUseReport


@dataclass(frozen=True)
class SkillRuntimeResult:
    query: str
    selected_skills: tuple[str, ...]
    answer: str
    context_tokens_estimate: int
    report: SkillUseReport


def run_with_skills(
    query: str,
    loader: SkillLoader,
    fact_text: tuple[str, ...] = (),
    *,
    max_matches: int = 3,
    recorder: SkillInvocationRecorder | None = None,
) -> str:
    result = run_with_skills_and_report(
        query,
        loader,
        fact_text=fact_text,
        max_matches=max_matches,
        recorder=recorder,
    )
    return result.answer


def run_with_skills_and_report(
    query: str,
    loader: SkillLoader,
    fact_text: tuple[str, ...] = (),
    *,
    max_matches: int = 3,
    recorder: SkillInvocationRecorder | None = None,
) -> SkillRuntimeResult:
    matches = match_skill(query, tuple(loader.as_map().values()), threshold=0.2)
    selected = tuple(match.skill_id for match in matches[:max_matches])

    rec = recorder if recorder is not None else SkillInvocationRecorder()
    skills_map = loader.as_map()
    if selected:
        for skill_id in selected:
            with rec.time_and_record(skill_id, trigger_text=query):
                _ = build_skill_context((skill_id,), fact_text, skills_by_id=skills_map)
        context = build_skill_context(selected, fact_text, skills_by_id=skills_map)
    else:
        context = build_skill_context(selected, fact_text, skills_by_id=skills_map)
    if not selected:
        answer = query
    else:
        answer = f"{query}\n{context}"

    report = SkillUseReport(
        query=query,
        selected_skills=selected,
        context_tokens_estimate=len(context.split()),
        answer=answer,
        verifier_result=None,
        generated_at=datetime.now(UTC),
    )
    return SkillRuntimeResult(
        query=query,
        selected_skills=selected,
        answer=answer,
        context_tokens_estimate=len(context.split()),
        report=report,
    )
