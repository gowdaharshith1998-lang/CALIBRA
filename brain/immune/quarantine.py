"""Metadata mutation helpers for quarantined graph content."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.graph_memory import GraphNode

from .immune_profile import ImmuneProfile


def quarantine_node(
    node: GraphNode,
    *,
    reason: str,
    profile: ImmuneProfile | None = None,
) -> GraphNode:
    metadata = dict(node.metadata or {})
    metadata["immune_state"] = "quarantined"
    metadata["quarantine_reason"] = reason
    metadata["quarantined_at"] = datetime.now(timezone.utc).isoformat()
    if profile is not None:
        metadata["immune_profile"] = {
            "state": profile.state,
            "risk_score": profile.risk_score,
            "reasons": list(profile.reasons),
        }
    node.metadata = metadata
    return node


def is_quarantined(node: GraphNode) -> bool:
    return node.metadata.get("immune_state") == "quarantined"


__all__ = ["quarantine_node", "is_quarantined"]
