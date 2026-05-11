"""Turn documents and claims into graph nodes and edges."""

from __future__ import annotations

from datetime import timezone
from typing import Sequence

from brain.graph_memory import GraphEdge, GraphNode

from .claim_extractor import ClaimCandidate
from .source_document import SourceDocument


def build_evidence_graph(
    document: SourceDocument,
    claim_candidates: Sequence[ClaimCandidate],
) -> tuple[GraphNode, tuple[GraphNode, ...], tuple[GraphEdge, ...]]:
    evidence_node_id = f"evidence-{document.id}"

    evidence = GraphNode(
        id=evidence_node_id,
        node_type="evidence",
        text=document.text[:500],
        confidence=min(0.9, 0.45 + (0.05 * len(claim_candidates))),
        created_at=document.created_at.astimezone(timezone.utc),
        updated_at=document.created_at.astimezone(timezone.utc),
        source_ids=(document.id,),
        metadata={
            "source_type": document.source_type,
            "created_utc": document.created_at.isoformat(),
            **document.metadata,
        },
        trust=0.75,
    )

    belief_nodes: list[GraphNode] = []
    edges: list[GraphEdge] = []

    for claim in claim_candidates:
        claim_node = GraphNode(
            id=claim.id,
            node_type="belief",
            text=claim.text,
            confidence=claim.confidence,
            source_ids=(document.id,),
            metadata={
                "source_document_id": claim.source_document_id,
                "source_span": claim.source_span,
                **claim.metadata,
            },
            trust=0.7,
        )
        edge = GraphEdge(
            id=f"derived_from-{claim.id}-to-{evidence_node_id}",
            source_id=claim.id,
            target_id=evidence_node_id,
            edge_type="derived_from",
            weight=claim.confidence,
            confidence=claim.confidence,
        )
        belief_nodes.append(claim_node)
        edges.append(edge)

    return evidence, tuple(belief_nodes), tuple(edges)
