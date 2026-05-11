"""Match incoming queries to likely skills."""

from __future__ import annotations

from dataclasses import dataclass

from .skill import Skill


@dataclass
class SkillMatch:
    skill_id: str
    score: float
    matched_triggers: tuple[str, ...]
    reason: str


_STAGE_BONUS = {
    "candidate": 0.00,
    "verified": 0.10,
    "precise": 0.20,
    "reflex": 0.35,
    "deprecated": -1.00,
}

_RISK_PENALTY = {
    "low": 0.00,
    "medium": 0.10,
    "high": 0.30,
}


class TriggerMatcher:
    def match(
        self,
        query: str,
        skills: list[Skill],
        *,
        limit: int = 5,
        include_deprecated: bool = False,
    ) -> list[SkillMatch]:
        query_terms = {q.strip().lower() for q in query.split() if q.strip()}
        if not query_terms:
            return []

        matches: list[SkillMatch] = []
        for skill in skills:
            if skill.stage == "deprecated" and not include_deprecated:
                continue
            trigger_set = set(skill.triggers)
            overlap = tuple(sorted(trigger_set.intersection(query_terms)))
            overlap_ratio = (len(overlap) / len(query_terms)) if query_terms else 0.0
            score = overlap_ratio + float(skill.reliability) + _STAGE_BONUS.get(skill.stage, 0.0)
            score -= _RISK_PENALTY.get(skill.risk, 0.2)
            if score < 0:
                score = 0.0
            matches.append(
                SkillMatch(
                    skill_id=skill.id,
                    score=float(round(score, 4)),
                    matched_triggers=overlap,
                    reason=(
                        f"overlap={len(overlap)}/{len(query_terms)} risk={skill.risk} "
                        f"stage={skill.stage} reliability={skill.reliability:.2f}"
                    ),
                )
            )

        matches.sort(key=lambda match: (match.score, match.skill_id), reverse=True)
        return matches[:limit]


__all__ = ["SkillMatch", "TriggerMatcher"]
