"""Tests for in-memory graph memory and traversals."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.graph_memory import (
    GraphEdge,
    GraphNode,
    GraphTraversal,
    InMemoryGraphMemory,
    QuantumGraphTraversal,
)


def _node(node_id: str, text: str, *, confidence: float = 0.5, trust: float = 0.5) -> GraphNode:
    return GraphNode(
        id=node_id,
        node_type="belief",
        text=text,
        confidence=confidence,
        trust=trust,
    )


def _edge(
    edge_id: str, source: str, target: str, edge_type: str, *, weight: float = 1.0
) -> GraphEdge:
    return GraphEdge(
        id=edge_id,
        source_id=source,
        target_id=target,
        edge_type=edge_type,
        weight=weight,
    )


def _sample_graph() -> InMemoryGraphMemory:
    g = InMemoryGraphMemory()
    g.add_node(_node("a1", "alpha cat", trust=0.9, confidence=0.7))
    g.add_node(_node("a2", "alpha dog", trust=0.2, confidence=0.5))
    g.add_node(_node("b1", "beta mouse"))
    g.add_edge(_edge("a1-a2", "a1", "a2", "supports"))
    g.add_edge(_edge("a2-b1", "a2", "b1", "derived_from"))
    return g


def test_graph_add_get_nodes_and_edges():
    g = _sample_graph()
    assert g.get_node("a1") is not None
    assert g.get_node("a2") is not None
    edges = g.all_edges()
    assert len(edges) == 2
    assert g.outgoing_edges("a1")[0].target_id == "a2"


def test_graph_neighbors():
    g = _sample_graph()
    neigh = {node.id for node in g.neighbors("a1")}
    assert neigh == {"a2"}
    neigh = {node.id for node in g.neighbors("a2")}
    assert neigh == {"a1", "b1"}


def test_find_by_text_ranking():
    g = _sample_graph()
    results = g.find_by_text("alpha", limit=2)
    assert [node.id for node in results] == ["a1", "a2"]


def test_find_by_text_disallows_zero_overlap_by_default():
    g = _sample_graph()
    assert g.find_by_text("unrelated", limit=10) == []
    assert {node.id for node in g.find_by_text("unrelated", limit=10, allow_zero_overlap=True)} == {
        "a1",
        "a2",
        "b1",
    }


def test_graph_traversal_ranks_relevant_and_trusted():
    g = InMemoryGraphMemory()
    g.add_node(_node("a1", "alpha cat", trust=0.9, confidence=0.7))
    g.add_node(_node("a2", "alpha dog", trust=0.2, confidence=0.5))
    traversal = GraphTraversal(g)
    result = traversal.traverse("alpha", limit=2, max_depth=2)
    assert result.ranked_node_ids[:2] == ("a1", "a2")
    assert len(result.visited_node_ids) >= 2
    assert result.score_by_node["a1"] > result.score_by_node["a2"]


def test_graph_traversal_requeues_when_score_improves():
    g = InMemoryGraphMemory()
    g.add_node(_node("a", "alpha", confidence=0.2, trust=0.9))
    g.add_node(_node("b", "beta", confidence=0.0, trust=0.0))
    g.add_node(_node("c", "gamma", confidence=0.0, trust=0.0))
    g.add_node(_node("d", "delta", confidence=0.0, trust=0.0))

    g.add_edge(_edge("a-c", "a", "c", "supports", weight=1.0))
    g.add_edge(_edge("c-b", "c", "b", "supports", weight=1.0))
    g.add_edge(_edge("a-b", "a", "b", "supports", weight=0.1))
    g.add_edge(_edge("b-d", "b", "d", "similar_to", weight=1.0))

    result = GraphTraversal(g).traverse("alpha", max_depth=3, limit=10)
    assert result.score_by_node["d"] > 1.0
    assert result.score_by_node["d"] > result.score_by_node["b"]


def test_quantum_traversal_contradiction_reduces_score():
    g = InMemoryGraphMemory()
    a = _node("a", "alpha", confidence=0.9, trust=0.9)
    b = _node("b", "beta", confidence=0.7, trust=0.8)
    c = _node("c", "alpha beta")
    g.add_node(a)
    g.add_node(b)
    g.add_node(c)
    g.add_edge(_edge("a-b", "a", "b", "contradicts"))
    g.add_edge(_edge("a-c", "a", "c", "supports"))

    base = GraphTraversal(g).traverse("alpha beta", start_node_ids=["a"])
    q = QuantumGraphTraversal(g).traverse("alpha beta", start_node_ids=["a"])

    assert q.score_by_node["a"] == base.score_by_node["a"]
    assert q.score_by_node["b"] < base.score_by_node["b"]
    assert q.interference_by_node.get("b") == "destructive"


def test_quantum_traversal_support_increases_score():
    g = InMemoryGraphMemory()
    a = _node("a", "alpha", confidence=0.9, trust=0.9)
    b = _node("b", "alpha beta", confidence=0.3, trust=0.2)
    g.add_node(a)
    g.add_node(b)
    g.add_edge(_edge("a-b", "a", "b", "supports"))

    base = GraphTraversal(g).traverse("alpha beta", start_node_ids=["a"], limit=2)
    q = QuantumGraphTraversal(g).traverse("alpha beta", start_node_ids=["a"], limit=2)

    assert q.score_by_node["b"] > base.score_by_node["b"]
    assert q.interference_by_node.get("b") == "constructive"


def test_quantum_traversal_incoming_edges_are_considered():
    g = InMemoryGraphMemory()
    a = _node("a", "alpha", confidence=0.9, trust=0.9)
    b = _node("b", "beta", confidence=0.0, trust=0.0)
    g.add_node(a)
    g.add_node(b)
    g.add_edge(_edge("b-a", "b", "a", "supports"))

    base = GraphTraversal(g).traverse("alpha", start_node_ids=["a"])
    q = QuantumGraphTraversal(g).traverse("alpha", start_node_ids=["a"])

    assert q.score_by_node["b"] > base.score_by_node["b"]
    assert q.interference_by_node.get("b") == "constructive"
