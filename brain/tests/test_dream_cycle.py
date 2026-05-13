"""Phase 40 dream-cycle consolidation checks."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from brain.dream import dream_cycle
from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory


def test_dream_cycle_recommends_merge_and_quarantine():
    graph = InMemoryGraphMemory()
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=5)

    evidence = GraphNode(id="e1", node_type="evidence", text="source evidence")
    fresh = GraphNode(
        id="b1",
        node_type="belief",
        text="Graph memory supports grounded answers.",
        source_ids=(evidence.id,),
    )
    duplicate_one = GraphNode(
        id="b2",
        node_type="belief",
        text="Graph memory supports grounded answers.",
        source_ids=(evidence.id,),
        trust=0.95,
    )
    stale = GraphNode(
        id="b3",
        node_type="belief",
        text="Old observation about agents.",
        trust=0.80,
        created_at=old,
        updated_at=old,
    )

    for node in (evidence, fresh, duplicate_one, stale):
        graph.add_node(node)

    graph.add_edge(GraphEdge(id="b1->e1", source_id="b1", target_id="e1", edge_type="derived_from"))
    graph.add_edge(GraphEdge(id="b2->e1", source_id="b2", target_id="e1", edge_type="derived_from"))

    report = dream_cycle(graph)

    assert "consolidate_duplicate_memories" in report.recommendations
    assert "quarantine_or_refresh_stale_nodes" in report.recommendations
    assert report.duplicate_nodes
    assert report.stale_nodes
