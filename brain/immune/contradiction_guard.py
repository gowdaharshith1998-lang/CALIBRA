"""Contradiction detection and profile generation for graph nodes."""

from __future__ import annotations

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory

from .immune_profile import ImmuneProfile


def _edge_state(edges: list[GraphEdge], node_id: str) -> tuple[int, bool]:
    contradiction_count = 0
    alternative_present = False
    for edge in edges:
        if edge.edge_type == "contradicts":
            contradiction_count += 1
        elif edge.edge_type == "alternative_to":
            alternative_present = True

    return contradiction_count, alternative_present


def evaluate_contradictions(
    node: GraphNode,
    graph: InMemoryGraphMemory,
) -> ImmuneProfile:
    incoming = graph.incoming_edges(node.id)
    outgoing = graph.outgoing_edges(node.id)
    contra_count_in, alt_in = _edge_state(incoming, node.id)
    contra_count_out, alt_out = _edge_state(outgoing, node.id)
    contradiction_count = contra_count_in + contra_count_out
    has_alternative = alt_in or alt_out

    if contradiction_count >= 2 or (node.trust < 0.25 and contradiction_count >= 1):
        return ImmuneProfile(
            node_id=node.id,
            state="quarantined",
            risk_score=0.95,
            reasons=(f"multiple contradictions ({contradiction_count})",),
        )

    if contradiction_count == 1:
        return ImmuneProfile(
            node_id=node.id,
            state="contested",
            risk_score=0.7,
            reasons=("single contradiction",),
        )

    if has_alternative:
        return ImmuneProfile(
            node_id=node.id,
            state="watched",
            risk_score=0.45,
            reasons=("alternative claim exists",),
        )

    return ImmuneProfile(
        node_id=node.id,
        state="trusted",
        risk_score=0.05,
        reasons=("no contradiction",),
    )


__all__ = ["evaluate_contradictions"]
