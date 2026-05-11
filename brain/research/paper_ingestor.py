"""Ingest manually provided paper text into graph memory."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from .research_pipeline import ResearchIngestionResult, ingest_research_source
from .source_fetcher import fetch_from_text


def ingest_paper_text(
    title: str,
    abstract: str,
    body: str,
    graph: InMemoryGraphMemory,
    *,
    uri: str = "manual:paper",
    policy: MemoryPolicy | None = None,
) -> ResearchIngestionResult:
    paper_text = "\n\n".join(part.strip() for part in (title, abstract, body) if part.strip())
    if not paper_text:
        raise ValueError("paper text must not be empty")

    source = fetch_from_text(
        uri,
        paper_text,
        source_type="paper",
        title=title,
        metadata={
            "has_abstract": bool(abstract.strip()),
            "body_length": len(body),
            "source_type_requested": "paper",
        },
    )
    return ingest_research_source(source, graph, policy=policy)


__all__ = ["ingest_paper_text"]
