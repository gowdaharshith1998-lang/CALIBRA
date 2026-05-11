"""Rule-based staleness assessment for graph nodes."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.graph_memory import GraphNode
from brain.reality.freshness import is_expired

from .immune_profile import ImmuneProfile


def _state_for_non_stale(trust: float) -> str:
    return "watched" if trust < 0.4 else "trusted"


def evaluate_staleness(
    node: GraphNode,
    *,
    now: datetime | None = None,
) -> ImmuneProfile:
    observed = node.updated_at if node.updated_at.tzinfo else node.updated_at.replace(tzinfo=timezone.utc)
    freshness = node.freshness
    trust = float(node.trust)

    if trust < 0.4:
        return ImmuneProfile(
            node_id=node.id,
            state="watched",
            risk_score=max(0.3, 1.0 - trust),
            reasons=("low trust source confidence",),
        )

    if freshness is None:
        return ImmuneProfile(
            node_id=node.id,
            state=_state_for_non_stale(trust),
            risk_score=1.0 - trust,
            reasons=("no freshness metadata",),
        )

    if freshness in {"live", "streaming"}:
        if is_expired(observed, freshness, now=now):
            return ImmuneProfile(
                node_id=node.id,
                state="contested",
                risk_score=0.65,
                reasons=(f"freshness expired ({freshness})", "live source stale risk"),
            )
        return ImmuneProfile(
            node_id=node.id,
            state="trusted",
            risk_score=0.15,
            reasons=("freshness current",),
        )

    if is_expired(observed, freshness, now=now):
        return ImmuneProfile(
            node_id=node.id,
            state="contested" if trust >= 0.5 else "watched",
            risk_score=0.55,
            reasons=(f"freshness expired ({freshness})",),
        )

    return ImmuneProfile(
        node_id=node.id,
        state="trusted",
        risk_score=0.1,
        reasons=("not expired",),
    )


__all__ = ["evaluate_staleness"]
