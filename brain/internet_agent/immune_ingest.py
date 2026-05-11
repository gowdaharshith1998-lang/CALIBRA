"""Research ingestion with immune filtering before graph writes."""

from __future__ import annotations

from dataclasses import dataclass

from brain.graph_memory import GraphNode, InMemoryGraphMemory
from brain.immune import evaluate_poison_text
from brain.ingestion.claim_extractor import ClaimCandidate, extract_claim_candidates
from brain.ingestion.evidence_linker import build_evidence_graph
from brain.ingestion.source_document import SourceDocument
from brain.research import dedupe_claims
from brain.research.claim_quality import filter_claim_candidates
from brain.storage import MemoryPolicy


@dataclass(frozen=True)
class ImmuneIngestResult:
    evidence_node_id: str
    accepted_claim_ids: tuple[str, ...]
    rejected_claim_ids: tuple[str, ...]
    quarantined_node_ids: tuple[str, ...]
    skipped_reason: str | None


def _build_candidate_node(document: SourceDocument, candidate: ClaimCandidate) -> GraphNode:
    return GraphNode(
        id=candidate.id,
        node_type="belief",
        text=candidate.text,
        trust=0.7,
        source_ids=(document.id,),
        metadata={
            "source_document_id": candidate.source_document_id,
            "source_span": candidate.source_span,
            **candidate.metadata,
            "source_type": document.source_type,
            "source_id": document.id,
            **document.metadata,
        },
    )


def ingest_with_immune_scan(
    document: SourceDocument,
    graph: InMemoryGraphMemory,
    *,
    policy: MemoryPolicy | None = None,
) -> ImmuneIngestResult:
    if policy is not None:
        if not policy.can_store_locally():
            return ImmuneIngestResult("", (), (), (), "local storage disabled by policy")
        if policy.requires_approval():
            return ImmuneIngestResult("", (), (), (), "policy requires user approval")

    candidates = tuple(
        filter_claim_candidates(
            list(extract_claim_candidates(document)),
        )
    )
    if not candidates:
        return ImmuneIngestResult(
            evidence_node_id="",
            accepted_claim_ids=(),
            rejected_claim_ids=(),
            quarantined_node_ids=(),
            skipped_reason="no usable claims after quality filtering",
        )

    deduped, updated_ids, skipped_ids = dedupe_claims(graph, candidates)

    accepted: list[ClaimCandidate] = []
    quarantined: list[str] = []
    rejected: list[str] = []

    for candidate in deduped:
        profile = evaluate_poison_text(_build_candidate_node(document, candidate))
        if profile.state == "quarantined":
            quarantined.append(candidate.id)
            rejected.append(candidate.id)
        else:
            accepted.append(candidate)

    if not accepted:
        return ImmuneIngestResult(
            evidence_node_id="",
            accepted_claim_ids=tuple(updated_ids),
            rejected_claim_ids=tuple(dict.fromkeys(skipped_ids + rejected)),
            quarantined_node_ids=tuple(quarantined),
            skipped_reason="no accepted claims after immune scan",
        )

    evidence_node, belief_nodes, edges = build_evidence_graph(document, tuple(accepted))
    graph.add_node(evidence_node)
    for claim_node in belief_nodes:
        graph.add_node(claim_node)
    for edge in edges:
        graph.add_edge(edge)

    accepted_ids = [node.id for node in belief_nodes] + updated_ids

    return ImmuneIngestResult(
        evidence_node_id=evidence_node.id,
        accepted_claim_ids=tuple(dict.fromkeys(accepted_ids)),
        rejected_claim_ids=tuple(dict.fromkeys(skipped_ids + rejected)),
        quarantined_node_ids=tuple(quarantined),
        skipped_reason=None,
    )


__all__ = ["ImmuneIngestResult", "ingest_with_immune_scan"]
