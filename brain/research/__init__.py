"""Read-only research ingestion adapters and adapters pipeline."""

from .claim_quality import (
    BOILERPLATE_PHRASES,
    HIGH_VALUE_KEYWORDS,
    VAGUE_PHRASES,
    ClaimQualityResult,
    evaluate_claim_quality,
    filter_claim_candidates,
    filter_claim_texts,
)
from .dedup import dedupe_claims, dedupe_sources, normalize_claim_text
from .github_ingestor import ingest_github_file_text, ingest_github_readme_text
from .paper_ingestor import ingest_paper_text
from .research_claims import research_source_to_document
from .research_pipeline import ResearchIngestionResult, ingest_research_source
from .research_source import ResearchSource, ResearchSourceType
from .source_fetcher import fetch_from_text, fetch_url
from .url_ingestor import ingest_url_text

__all__ = [
    "ResearchSource",
    "ResearchSourceType",
    "ResearchIngestionResult",
    "BOILERPLATE_PHRASES",
    "ClaimQualityResult",
    "HIGH_VALUE_KEYWORDS",
    "VAGUE_PHRASES",
    "dedupe_claims",
    "dedupe_sources",
    "evaluate_claim_quality",
    "filter_claim_candidates",
    "filter_claim_texts",
    "normalize_claim_text",
    "fetch_from_text",
    "fetch_url",
    "ingest_url_text",
    "ingest_paper_text",
    "ingest_github_file_text",
    "ingest_github_readme_text",
    "research_source_to_document",
    "ingest_research_source",
]
