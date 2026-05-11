"""Research ingestion pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from brain.ingestion.graph_writer import IngestionResult, write_document_to_graph

from .research_claims import research_source_to_document
from .research_source import ResearchSource


@dataclass
class ResearchIngestionResult:
    source_id: str
    document_id: str
    evidence_node_id: str
    claim_node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    skipped_reason: str | None = None
    metadata: dict = field(default_factory=dict)


def ingest_research_source(
    source: ResearchSource,
    graph: InMemoryGraphMemory,
    *,
    policy: MemoryPolicy | None = None,
) -> ResearchIngestionResult:
    document = research_source_to_document(source)
    result = write_document_to_graph(document, graph, policy=policy)

    return ResearchIngestionResult(
        source_id=source.id,
        document_id=result.document_id,
        evidence_node_id=result.evidence_node_id,
        claim_node_ids=result.claim_node_ids,
        edge_ids=result.edge_ids,
        skipped_reason=result.skipped_reason,
        metadata={
            "source_type": source.source_type,
            "uri": source.uri,
            "title": source.title,
            "fetched_at": source.fetched_at.astimezone(timezone.utc).isoformat(),
        },
    )


__all__ = ["ResearchIngestionResult", "ingest_research_source"]
