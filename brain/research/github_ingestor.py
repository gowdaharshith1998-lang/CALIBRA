"""Ingestor helpers for GitHub README and file text sources."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory
from brain.storage import MemoryPolicy

from .research_pipeline import ResearchIngestionResult, ingest_research_source
from .source_fetcher import fetch_from_text


def ingest_github_readme_text(
    repo_uri: str,
    readme_text: str,
    graph: InMemoryGraphMemory,
    *,
    title: str | None = None,
    policy: MemoryPolicy | None = None,
) -> ResearchIngestionResult:
    source = fetch_from_text(
        repo_uri,
        readme_text,
        source_type="github_readme",
        title=title or f"GitHub README {repo_uri}",
        metadata={"ingest_entrypoint": "github_ingestor", "github_part": "readme"},
    )
    return ingest_research_source(source, graph, policy=policy)


def ingest_github_file_text(
    file_uri: str,
    file_text: str,
    graph: InMemoryGraphMemory,
    *,
    title: str | None = None,
    policy: MemoryPolicy | None = None,
) -> ResearchIngestionResult:
    source = fetch_from_text(
        file_uri,
        file_text,
        source_type="github_file",
        title=title or f"GitHub file {file_uri}",
        metadata={"ingest_entrypoint": "github_ingestor", "github_part": "file"},
    )
    return ingest_research_source(source, graph, policy=policy)


__all__ = ["ingest_github_readme_text", "ingest_github_file_text"]
