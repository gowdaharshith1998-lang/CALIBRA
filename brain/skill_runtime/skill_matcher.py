"""Match a query against available skill names and metadata."""

from __future__ import annotations

from dataclasses import dataclass

from .skill_loader import _SkillLike


@dataclass(frozen=True)
class SkillMatch:
    skill_id: str
    score: float
    reason: str


def _token_overlap(a: str, b: str) -> float:
    a_terms = tuple(token for token in a.lower().split() if token)
    b_terms = tuple(token for token in b.lower().split() if token)
    if not a_terms or not b_terms:
        return 0.0
    return len(set(a_terms).intersection(set(b_terms))) / len(set(a_terms))


def score_skill(query: str, skill: _SkillLike) -> float:
    q = query.lower().strip()
    if not q or not skill.name:
        return 0.0

    score = _token_overlap(q, skill.name)
    if q in skill.name.lower() or skill.name.lower() in q:
        score = max(score, 0.75)

    if skill.description:
        desc_overlap = _token_overlap(q, skill.description)
        score += min(0.25, desc_overlap)

    return min(1.0, score)


def match_skill(
    query: str, skills: tuple[_SkillLike, ...], *, threshold: float = 0.25
) -> tuple[SkillMatch, ...]:
    matches: list[SkillMatch] = []
    for skill in skills:
        score = score_skill(query, skill)
        if score >= threshold:
            matches.append(
                SkillMatch(
                    skill_id=skill.id,
                    score=round(score, 4),
                    reason=(
                        f"matched on {skill.name!r} (score={score:.3f}, "
                        f"task_type={skill.task_type or 'generic'})"
                    ),
                )
            )
    matches.sort(key=lambda item: (item.score, item.skill_id), reverse=True)
    return tuple(matches)
