"""Weak claim heuristics for memory-quality sweeps."""

from __future__ import annotations

from dataclasses import dataclass

from brain.immune import evaluate_poison_text, is_quarantined
from brain.graph_memory import InMemoryGraphMemory

from brain.research.claim_quality import is_boilerplate, is_too_short


LOW_TRUST_THRESHOLD = 0.45


@dataclass(frozen=True)
class WeakClaim:
    node_id: str
    reasons: tuple[str, ...]


def _claim_has_evidence_edge(graph: InMemoryGraphMemory, node_id: str) -> bool:
    outgoing = graph.outgoing_edges(node_id, edge_types={"derived_from"})
    incoming = graph.incoming_edges(node_id, edge_types={"derived_from"})
    return bool(outgoing or incoming)


def _assess_reason(node, has_evidence: bool) -> tuple[str, ...]:
    reasons: list[str] = []
    if is_too_short(node.text):
        reasons.append("too_short")
    if is_boilerplate(node.text):
        reasons.append("boilerplate")
    if node.trust < LOW_TRUST_THRESHOLD:
        reasons.append("low_trust")
    if not has_evidence:
        reasons.append("no_evidence_edge")
    return tuple(reasons)


def detect_weak_claims(graph: InMemoryGraphMemory) -> tuple[WeakClaim, ...]:
    """Detect weak belief nodes with deterministic ordering."""

    weak: list[WeakClaim] = []
    for node in sorted(graph.all_nodes(), key=lambda item: item.id):
        if node.node_type != "belief":
            continue
        if is_quarantined(node):
            continue
        reasons = _assess_reason(node, has_evidence=_claim_has_evidence_edge(graph, node.id))
        if reasons:
            weak.append(WeakClaim(node_id=node.id, reasons=reasons))
    return tuple(weak)


def weak_node_ids(graph: InMemoryGraphMemory) -> tuple[str, ...]:
    return tuple(item.node_id for item in detect_weak_claims(graph))


__all__ = ["LOW_TRUST_THRESHOLD", "WeakClaim", "detect_weak_claims", "weak_node_ids"]
