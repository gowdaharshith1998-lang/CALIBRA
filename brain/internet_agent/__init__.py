"""Read-only internet research modules for Phase 27."""

from .immune_ingest import ImmuneIngestResult, ingest_with_immune_scan
from .read_only_agent import InternetAgentResult, ReadOnlyInternetAgent
from .search_plan import SearchPlan, SourceSpec, build_search_plan
from .source_plan import PreparedSource, resolve_search_plan

__all__ = [
    "ImmuneIngestResult",
    "InternetAgentResult",
    "PreparedSource",
    "ReadOnlyInternetAgent",
    "SearchPlan",
    "SourceSpec",
    "build_search_plan",
    "ingest_with_immune_scan",
    "resolve_search_plan",
]
