"""Persist extracted claims into an in-memory graph with policy checks."""

from __future__ import annotations

from collections.abc import Sequence

from dataclasses import dataclass

from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from .claim_extractor import extract_claim_candidates
from .evidence_linker import build_evidence_graph
from .source_document import SourceDocument


@dataclass
class IngestionResult:
    document_id: str
    evidence_node_id: str
    claim_node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    skipped_reason: str | None = None


def _skip(document_id: str, reason: str) -> IngestionResult:
    return IngestionResult(
        document_id=document_id,
        evidence_node_id="",
        claim_node_ids=(),
        edge_ids=(),
        skipped_reason=reason,
    )


def write_document_to_graph(
    document: SourceDocument,
    graph: InMemoryGraphMemory,
    *,
    claim_candidates: Sequence | None = None,
    policy: MemoryPolicy | None = None,
) -> IngestionResult:
    if policy is not None:
        if not policy.can_store_locally():
            return _skip(document.id, "local storage disabled by policy")
        if policy.requires_approval():
            return _skip(document.id, "policy requires user approval")

    if claim_candidates is None:
        claim_candidates = extract_claim_candidates(document)
    if not claim_candidates:
        return _skip(document.id, "no usable claims after quality filtering")

    evidence_node, belief_nodes, edges = build_evidence_graph(
        document,
        claim_candidates,
    )

    graph.add_node(evidence_node)
    for claim_node in belief_nodes:
        graph.add_node(claim_node)
    for edge in edges:
        graph.add_edge(edge)

    return IngestionResult(
        document_id=document.id,
        evidence_node_id=evidence_node.id,
        claim_node_ids=tuple(node.id for node in belief_nodes),
        edge_ids=tuple(edge.id for edge in edges),
        skipped_reason=None,
    )
