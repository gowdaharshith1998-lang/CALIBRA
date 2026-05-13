"""Phase 35 quantum memory retrieval scoring checks."""

from __future__ import annotations

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory

from brain.quantum_memory import collapse_nodes, traverse_memory


def _build_graph() -> InMemoryGraphMemory:
    graph = InMemoryGraphMemory()

    evidence = GraphNode(
        id="e1",
        node_type="evidence",
        text="trusted ingestion source",
    )
    graph.add_node(evidence)

    trusted = GraphNode(
        id="b1",
        node_type="belief",
        text="Graph memory enables deterministic synthesis for local models.",
        trust=0.95,
        source_ids=(evidence.id,),
        metadata={"source_type": "manual_text"},
    )
    weak = GraphNode(
        id="b2",
        node_type="belief",
        text="It is good.",
        trust=0.20,
        source_ids=(),
    )
    duplicate_one = GraphNode(
        id="b3",
        node_type="belief",
        text="Graph memory speeds up local agents.",
        trust=0.90,
        source_ids=(evidence.id,),
        metadata={"source_type": "manual_text"},
    )
    duplicate_two = GraphNode(
        id="b4",
        node_type="belief",
        text="Graph memory speeds up local agents.",
        trust=0.88,
        source_ids=(evidence.id,),
        metadata={"source_type": "manual_text"},
    )

    for node in (trusted, weak, duplicate_one, duplicate_two):
        graph.add_node(node)

    graph.add_edge(GraphEdge(id="b1->e1", source_id="b1", target_id="e1", edge_type="derived_from"))
    graph.add_edge(GraphEdge(id="b3->e1", source_id="b3", target_id="e1", edge_type="derived_from"))
    graph.add_edge(GraphEdge(id="b4->e1", source_id="b4", target_id="e1", edge_type="derived_from"))

    return graph


def test_trusted_facts_score_above_weak_facts():
    graph = _build_graph()
    amplitudes = traverse_memory(graph, "graph memory")
    by_id = {item.node_id: item.score for item in amplitudes}

    assert by_id["b1"] > by_id["b2"]
    assert by_id["b1"] >= by_id["b3"]


def test_duplicate_claims_do_not_dominate():
    graph = _build_graph()
    amplitudes = traverse_memory(graph, "graph memory")
    collapsed = collapse_nodes("graph memory", amplitudes, limit=4)

    # Duplicate text "Graph memory speeds up local agents." should contribute one fact.
    assert "Graph memory speeds up local agents." in collapsed.facts
    assert collapsed.facts.count("Graph memory speeds up local agents.") == 1


def test_collapse_is_deterministic_and_query_focused():
    graph = _build_graph()
    first = collapse_nodes("graph memory", traverse_memory(graph, "graph memory"), limit=4)
    second = collapse_nodes("graph memory", traverse_memory(graph, "graph memory"), limit=4)

    assert first == second
    assert any("graph memory" in fact.lower() for fact in first.facts)
