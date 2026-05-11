"""Skill-focused replay analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha1

from brain.skills import Skill

from .replay_event import ReplayEvent
from .replay_result import ReplayResult
from .replay_scanner import ReplayScanner


def _result_id(*parts: str) -> str:
    return f"replay-skills-{sha1('|'.join(parts).encode('utf-8')).hexdigest()[:16]}"


class SkillReplay:
    def __init__(self, scanner: ReplayScanner | None = None) -> None:
        self.scanner = scanner or ReplayScanner()

    def run(self, skills: list[Skill]) -> ReplayResult:
        events = self.scanner.scan_skills(skills)
        event_types = tuple(event.replay_type for event in events)

        recommendations: list[str] = []
        if "immune_repair" in event_types:
            recommendations.append("invalidate_unreliable_skills")
        if "skill_candidate" in event_types:
            recommendations.append("promote_and_validate_skills")
        if not recommendations:
            recommendations.append("no_action")

        return ReplayResult(
            id=_result_id("skill", str(len(skills))),
            created_at=datetime.now(timezone.utc),
            events=tuple(events),
            recommended_actions=tuple(dict.fromkeys(recommendations)),
            metadata={"skill_count": len(skills), "event_count": len(events)},
        )
