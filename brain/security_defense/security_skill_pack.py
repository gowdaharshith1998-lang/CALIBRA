"""Security defensive skill descriptors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SecuritySkill:
    name: str
    severity: str


def build_security_skills() -> tuple[SecuritySkill, ...]:
    return (
        SecuritySkill(name="identify_risky_code", severity="medium"),
        SecuritySkill(name="recommend_defensive_patch", severity="low"),
    )
