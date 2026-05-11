"""Resolve source candidates into :class:`ResearchSource` instances."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any

from brain.research import ResearchSource
from brain.research.source_fetcher import fetch_from_text, fetch_url

from .search_plan import SearchPlan


@dataclass(frozen=True)
class PreparedSource:
    source: ResearchSource
    raw: str


def resolve_search_plan(
    plan: SearchPlan,
    fetcher: Callable[[str], ResearchSource] = fetch_url,
) -> tuple[PreparedSource, ...]:
    """Resolve search-plan source items into research-ready sources.

    If text is already provided, no network fetch is required. Network fetch is
    used only when ``text`` is absent and a fetcher is supplied.
    """

    if not plan.sources:
        return ()

    resolved: list[PreparedSource] = []
    for spec in plan.sources:
        if spec.text is not None:
            resolved_source = fetch_from_text(
                spec.uri,
                spec.text,
                source_type=spec.source_type,
                title=spec.title,
                metadata={"source_plan": plan.query, **spec.metadata},
            )
            raw_text = spec.text
        else:
            fetched = fetcher(spec.uri)
            if isinstance(fetched, ResearchSource):
                resolved_source = fetched
                raw_text = fetched.text
            else:
                raise ValueError("fetcher must return a ResearchSource")

        resolved.append(PreparedSource(source=resolved_source, raw=raw_text))

    return tuple(resolved)


__all__ = ["PreparedSource", "resolve_search_plan"]
