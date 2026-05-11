"""Source-plan utilities for read-only internet research."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceSpec:
    uri: str
    title: str | None = None
    text: str | None = None
    source_type: str = "web_page"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchPlan:
    query: str
    sources: tuple[SourceSpec, ...]


def build_search_plan(query: str, sources: tuple[SourceSpec, ...] | list[SourceSpec]) -> SearchPlan:
    """Build a deterministic source plan.

    This is intentionally read-only and deterministic: it records user-provided
    or caller-provided source candidates without any crawling behavior.
    """

    normalized_query = (query or "").strip()
    if not normalized_query:
        raise ValueError("query must be non-empty")

    if not sources:
        return SearchPlan(query=normalized_query, sources=())

    return SearchPlan(query=normalized_query, sources=tuple(sources))


__all__ = ["SourceSpec", "SearchPlan", "build_search_plan"]
