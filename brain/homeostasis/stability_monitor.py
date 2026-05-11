"""Aggregate homeostasis monitor."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from brain.graph_memory import InMemoryGraphMemory
from brain.skills import Skill

from .homeostasis_report import HomeostasisReport
from .signals import (
    compute_cognitive_temperature,
    compute_contradiction_pressure,
    compute_low_trust_ratio,
    compute_memory_metabolism,
)


class StabilityMonitor:
    def inspect(
        self, graph: InMemoryGraphMemory, skills: list[Skill] | None = None
    ) -> HomeostasisReport:
        base_signals = [
            compute_contradiction_pressure(graph),
            compute_low_trust_ratio(graph),
            compute_memory_metabolism(graph),
        ]
        signals = (*base_signals, compute_cognitive_temperature(base_signals))
        actions = set()

        for signal in signals:
            if signal.name == "low_trust_ratio" and signal.severity != "stable":
                actions.add("review_low_trust_memory")
            if signal.name == "contradiction_pressure" and signal.severity != "stable":
                actions.add("quarantine_contested_nodes")
                actions.add("run_replay")
            if signal.name == "memory_metabolism" and signal.severity != "stable":
                actions.add("refresh_stale_sources")
        if skills and any(skill.risk == "high" or skill.reliability < 0.5 for skill in skills):
            actions.add("review_skills")
        if not actions:
            actions.add("no_action")

        return HomeostasisReport(
            id=f"homeostasis-{uuid4().hex[:12]}",
            created_at=datetime.now(timezone.utc),
            signals=signals,
            recommended_actions=tuple(sorted(actions)),
        )


__all__ = ["StabilityMonitor"]
