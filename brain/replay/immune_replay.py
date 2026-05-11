"""Immune profile replay analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha1

from brain.immune import ImmuneProfile

from .replay_event import ReplayEvent
from .replay_result import ReplayResult


def _result_id(*parts: str) -> str:
    return f"replay-immune-{sha1('|'.join(parts).encode('utf-8')).hexdigest()[:16]}"


class ImmuneReplay:
    def run(self, profiles: list[ImmuneProfile]) -> ReplayResult:
        events: list[ReplayEvent] = []
        for i, profile in enumerate(profiles):
            if profile.state == "quarantined":
                events.append(
                    ReplayEvent(
                        id=f"imm-{profile.node_id}-{i}",
                        replay_type="immune_repair",
                        source_ids=(profile.node_id,),
                        summary=f"quarantined profile for node {profile.node_id}: {profile.risk_score:.2f}",
                        metadata={"state": profile.state},
                    )
                )
                continue
            if profile.state in {"contested", "deprecated"}:
                events.append(
                    ReplayEvent(
                        id=f"imm-{profile.node_id}-{i}",
                        replay_type="memory_review",
                        source_ids=(profile.node_id,),
                        summary=f"contested/deprecated profile for node {profile.node_id}",
                        metadata={"state": profile.state},
                    )
                )
            elif profile.state == "watched":
                events.append(
                    ReplayEvent(
                        id=f"imm-{profile.node_id}-{i}",
                        replay_type="memory_review",
                        source_ids=(profile.node_id,),
                        summary=f"watched profile for node {profile.node_id}",
                        metadata={"state": profile.state},
                    )
                )

        event_types = tuple(event.replay_type for event in events)
        recommendations: list[str] = []
        if "immune_repair" in event_types:
            recommendations.append("quarantine_or_deprecate")
        if "memory_review" in event_types:
            recommendations.append("refresh_source")
        if not recommendations:
            recommendations.append("no_action")

        return ReplayResult(
            id=_result_id("immune", str(len(profiles))),
            created_at=datetime.now(timezone.utc),
            events=tuple(events),
            recommended_actions=tuple(dict.fromkeys(recommendations)),
            metadata={"profile_count": len(profiles)},
        )
