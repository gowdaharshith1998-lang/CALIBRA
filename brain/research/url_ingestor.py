"""Ingest URL-provenance research text into graph memory."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from .research_pipeline import ResearchIngestionResult, ingest_research_source
from .source_fetcher import fetch_from_text


def ingest_url_text(
    uri: str,
    text: str,
    graph: InMemoryGraphMemory,
    *,
    source_type: str = "web_page",
    title: str | None = None,
    policy: MemoryPolicy | None = None,
) -> ResearchIngestionResult:
    source = fetch_from_text(
        uri,
        text,
        source_type=source_type,
        title=title,
        metadata={"ingest_entrypoint": "url_ingestor", "source_type_requested": source_type},
    )

    return ingest_research_source(source, graph, policy=policy)


__all__ = ["ingest_url_text"]
