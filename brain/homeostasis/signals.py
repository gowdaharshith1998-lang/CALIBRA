"""Homeostasis signal computation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone

from brain.graph_memory import InMemoryGraphMemory
from brain.reality.freshness import is_expired


_SEVERITIES = ("stable", "watch", "unstable", "critical")


@dataclass
class HomeostasisSignal:
    name: str
    value: float
    severity: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITIES:
            raise ValueError(f"invalid severity: {self.severity!r}")
        self.value = max(0.0, min(1.0, float(self.value)))
        self.reasons = tuple(reason for reason in self.reasons if reason)


def _severity(value: float) -> str:
    if value >= 0.8:
        return "critical"
    if value > 0.5:
        return "unstable"
    if value > 0.0:
        return "watch"
    return "stable"


def compute_contradiction_pressure(graph: InMemoryGraphMemory) -> HomeostasisSignal:
    edges = graph.all_edges()
    contested = [
        edge for edge in edges if edge.edge_type in {"contradicts", "alternative_to"}
    ]
    value = len(contested) / max(1, len(edges))
    return HomeostasisSignal(
        name="contradiction_pressure",
        value=value,
        severity=_severity(value),
        reasons=(f"{len(contested)} contested edges",),
    )


def compute_low_trust_ratio(graph: InMemoryGraphMemory) -> HomeostasisSignal:
    nodes = graph.all_nodes()
    low = [node for node in nodes if node.trust < 0.45]
    value = len(low) / max(1, len(nodes))
    return HomeostasisSignal(
        name="low_trust_ratio",
        value=value,
        severity=_severity(value),
        reasons=(f"{len(low)} low-trust nodes",),
    )


def compute_memory_metabolism(graph: InMemoryGraphMemory) -> HomeostasisSignal:
    nodes = graph.all_nodes()
    now = datetime.now(timezone.utc)
    stale_or_quarantined = []
    for node in nodes:
        immune_state = node.metadata.get("immune_state")
        if immune_state in {"quarantined", "contested", "deprecated"}:
            stale_or_quarantined.append(node)
            continue
        if node.freshness and _is_node_stale(node.updated_at, node.freshness, now=now):
            stale_or_quarantined.append(node)
    value = len(stale_or_quarantined) / max(1, len(nodes))
    return HomeostasisSignal(
        name="memory_metabolism",
        value=value,
        severity=_severity(value),
        reasons=(f"{len(stale_or_quarantined)} stale or quarantined nodes",),
    )


def compute_cognitive_temperature(
    signals: list[HomeostasisSignal],
) -> HomeostasisSignal:
    if not signals:
        return HomeostasisSignal("cognitive_temperature", 0.0, "stable", ("no signals",))
    value = max(signal.value for signal in signals)
    unstable = tuple(signal.name for signal in signals if signal.severity != "stable")
    return HomeostasisSignal(
        name="cognitive_temperature",
        value=value,
        severity=_severity(value),
        reasons=unstable or ("all signals stable",),
    )


def _is_node_stale(observed_at: datetime, freshness: str, *, now: datetime) -> bool:
    if is_expired(observed_at, freshness, now=now):
        return True
    match = re.fullmatch(r"P(\d+)D", freshness)
    if match:
        if observed_at.tzinfo is None:
            observed_at = observed_at.replace(tzinfo=timezone.utc)
        return (now - observed_at).days > int(match.group(1))
    return False


__all__ = [
    "HomeostasisSignal",
    "compute_cognitive_temperature",
    "compute_contradiction_pressure",
    "compute_low_trust_ratio",
    "compute_memory_metabolism",
]
