"""Interference helpers for quantum-memory retrieval."""

from __future__ import annotations

from dataclasses import dataclass

from brain.graph_memory import InMemoryGraphMemory


@dataclass(frozen=True)
class InterferenceProfile:
    node_id: str
    agreement_boost: float
    contradiction_penalty: float


def interfere(amp_a: complex, amp_b: complex) -> dict[str, float]:
    """Textbook two-path interference terms from two complex amplitudes."""
    classical_sum = float(abs(amp_a) ** 2 + abs(amp_b) ** 2)
    quantum_sum = float(abs(amp_a + amp_b) ** 2)
    interference_term = float((amp_a.conjugate() * amp_b).real * 2.0)
    return {
        "classical_sum": classical_sum,
        "quantum_sum": quantum_sum,
        "interference_term": interference_term,
    }


def compute_interference(
    graph: InMemoryGraphMemory, node_ids: tuple[str, ...]
) -> tuple[InterferenceProfile, ...]:
    """Legacy compatibility helper used by legacy traversal code."""
    profiles: list[InterferenceProfile] = []
    for node_id in node_ids:
        if graph.get_node(node_id) is None:
            continue

        outgoing = tuple(
            e
            for e in graph.outgoing_edges(node_id)
            if e.edge_type in {"supports", "contradicts", "similar_to", "alternative_to"}
        )
        incoming = tuple(
            e
            for e in graph.incoming_edges(node_id)
            if e.edge_type in {"supports", "contradicts", "similar_to", "alternative_to"}
        )

        support_count = sum(1 for edge in outgoing + incoming if edge.edge_type == "supports")
        similar_count = sum(1 for edge in outgoing + incoming if edge.edge_type == "similar_to")
        contradiction_count = sum(
            1 for edge in outgoing + incoming if edge.edge_type == "contradicts"
        )

        agreement = min(0.25, 0.08 * support_count + 0.03 * similar_count)
        contradiction = min(0.40, 0.12 * contradiction_count)

        profiles.append(
            InterferenceProfile(
                node_id=node_id,
                agreement_boost=agreement,
                contradiction_penalty=contradiction,
            )
        )

    return tuple(sorted(profiles, key=lambda item: item.node_id))


__all__ = ["InterferenceProfile", "compute_interference", "interfere"]
