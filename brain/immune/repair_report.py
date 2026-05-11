"""Repair recommendation reports for immune profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .immune_profile import ImmuneProfile, severity_rank


@dataclass
class RepairReport:
    id: str
    created_at: datetime
    affected_node_ids: tuple[str, ...]
    reasons: tuple[str, ...]
    recommended_action: str
    metadata: dict = field(default_factory=dict)


def _best_action(profiles: list[ImmuneProfile]) -> str:
    if any(p.state == "quarantined" for p in profiles):
        return "quarantine"
    if any(p.state == "deprecated" for p in profiles):
        return "deprecate"
    if any(p.state == "contested" for p in profiles):
        return "refresh_source"
    if any(p.state == "watched" for p in profiles):
        return "human_review"
    return "no_action"


def generate_repair_report(profiles: list[ImmuneProfile]) -> RepairReport:
    if not profiles:
        return RepairReport(
            id="repair-empty",
            created_at=datetime.now(timezone.utc),
            affected_node_ids=(),
            reasons=("no profiles provided",),
            recommended_action="no_action",
        )

    profiles_sorted = sorted(profiles, key=lambda p: p.node_id)
    affected_node_ids = tuple(p.node_id for p in profiles_sorted)
    reasons = tuple({reason for profile in profiles for reason in profile.reasons})
    action = _best_action(profiles)

    return RepairReport(
        id=f"repair-{profiles_sorted[0].node_id}",
        created_at=datetime.now(timezone.utc),
        affected_node_ids=affected_node_ids,
        reasons=reasons,
        recommended_action=action,
        metadata={"n_profiles": len(profiles)},
    )


__all__ = ["RepairReport", "generate_repair_report"]
