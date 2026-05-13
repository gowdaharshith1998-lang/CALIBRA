"""Benna-Fusi inspired edge weight dynamics for live memory graphs."""

from __future__ import annotations

import math
from typing import Protocol

from .edge import GraphEdge


TAU_FAST = 60.0
TAU_SLOW = 86_400.0
DEFAULT_ALPHA = 0.3


class _GraphLike(Protocol):
    def all_edges(self) -> list[GraphEdge]: ...


def _metadata_float(edge: GraphEdge, key: str, default: float) -> float:
    value = edge.metadata.get(key, default)
    if isinstance(value, (int, float)):
        return float(value)
    return default


def tick_edge(edge: GraphEdge, dt: float, *, alpha: float = DEFAULT_ALPHA) -> GraphEdge:
    """Advance one edge's fast/slow memory traces and effective weight."""
    dt = max(0.0, float(dt))
    alpha = max(0.0, min(1.0, float(alpha)))
    baseline = float(edge.weight)
    fast = _metadata_float(edge, "weight_fast", baseline)
    slow = _metadata_float(edge, "weight_slow", baseline)

    if dt > 0.0:
        fast *= math.exp(-dt / TAU_FAST)
        slow += (fast - slow) * (1.0 - math.exp(-dt / TAU_SLOW))

    effective = fast if fast == slow else (alpha * fast) + ((1.0 - alpha) * slow)
    edge.metadata["weight_fast"] = fast
    edge.metadata["weight_slow"] = slow
    edge.metadata["effective_weight"] = effective
    edge.metadata["fast_slow_ratio"] = fast / max(abs(slow), 1e-9)
    edge.weight = effective
    return edge


def tick(graph: _GraphLike, dt: float) -> list[GraphEdge]:
    """Advance all graph edges and return changed edges for streaming."""
    return [tick_edge(edge, dt) for edge in graph.all_edges()]
