"""Adapters from research source objects to ingestion documents."""

from __future__ import annotations

from datetime import timezone

from brain.ingestion import SourceDocument
from brain.ingestion.source_document import SourceType
from brain.reality.source_trust import trust_for_source_type

from .research_source import ResearchSource


def _normalize_source_type(source_type: str) -> SourceType:
    if source_type in {"web_page", "official_doc"}:
        return "web_page"
    if source_type == "paper":
        return "uploaded_file"
    if source_type in {"github_readme", "github_file"}:
        return "uploaded_file"
    if source_type == "manual_text":
        return "manual_note"
    raise ValueError(f"unsupported source_type mapping: {source_type!r}")


def research_source_to_document(source: ResearchSource) -> SourceDocument:
    source_type = _normalize_source_type(source.source_type)
    trust_lookup = {
        "official_doc": "official_site",
        "paper": "academic_paper",
        "github_readme": "uploaded_file",
        "github_file": "uploaded_file",
        "web_page": "random_web",
        "manual_text": "manual_note",
    }.get(source.source_type, source_type)
    trust = trust_for_source_type(trust_lookup)
    freshness = source.metadata.get("freshness")

    return SourceDocument(
        id=source.id,
        source_type=source_type,
        text=source.text,
        created_at=source.fetched_at.astimezone(timezone.utc),
        metadata={
            "research_source_id": source.id,
            "uri": source.uri,
            "title": source.title,
            "source_type": source.source_type,
            "fetched_at": source.fetched_at.isoformat(),
            "source_trust": trust,
            "freshness": freshness,
            **source.metadata,
        },
    )


__all__ = ["research_source_to_document"]
