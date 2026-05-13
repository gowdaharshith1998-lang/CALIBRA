"""Tests for live graph edge dynamics."""

from __future__ import annotations

import math

from brain.graph_memory.edge import GraphEdge
from brain.graph_memory.edge_dynamics import TAU_FAST, TAU_SLOW, tick_edge


def test_tick_edge_updates_benna_fusi_fast_and_slow_weights() -> None:
    edge = GraphEdge(id="e1", source_id="a", target_id="b", edge_type="supports", weight=1.0)
    edge.metadata["weight_fast"] = 1.0
    edge.metadata["weight_slow"] = 0.2

    tick_edge(edge, dt=10.0, alpha=0.3)

    expected_fast = 1.0 * math.exp(-10.0 / TAU_FAST)
    expected_slow = 0.2 + ((expected_fast - 0.2) * (1.0 - math.exp(-10.0 / TAU_SLOW)))
    expected_effective = 0.3 * expected_fast + 0.7 * expected_slow

    assert edge.metadata["weight_fast"] == expected_fast
    assert edge.metadata["weight_slow"] == expected_slow
    assert edge.metadata["effective_weight"] == expected_effective
    assert edge.weight == expected_effective


def test_tick_edge_seeds_weights_from_existing_edge_weight() -> None:
    edge = GraphEdge(id="e2", source_id="a", target_id="b", edge_type="supports", weight=0.8)

    tick_edge(edge, dt=0.0)

    assert edge.metadata["weight_fast"] == 0.8
    assert edge.metadata["weight_slow"] == 0.8
    assert edge.metadata["effective_weight"] == 0.8
