"""Mutable tracker for skill execution outcomes."""

from __future__ import annotations

from datetime import datetime, timezone

from .skill import Skill


class ReliabilityTracker:
    def record_outcome(
        self,
        skill: Skill,
        *,
        success: bool,
        evidence: str = "",
    ) -> Skill:
        outcomes: list[dict] = list(skill.metadata.get("outcomes", []))
        outcomes.append(
            {
                "success": bool(success),
                "evidence": evidence,
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        skill.metadata["outcomes"] = outcomes

        if success:
            skill.record_success()
        else:
            skill.record_failure()
        return skill

    def recompute_all(self, skills: list[Skill]) -> list[Skill]:
        for skill in skills:
            skill.recompute_reliability()
        return skills


__all__ = ["ReliabilityTracker"]
