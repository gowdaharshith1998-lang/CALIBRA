"""Read-only internet research agent orchestration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from brain.context import GraphContextBuilder
from brain.graph_memory import InMemoryGraphMemory
from brain.research import ResearchSource, research_source_to_document
from brain.storage import MemoryPolicy

from .immune_ingest import ingest_with_immune_scan
from .search_plan import SearchPlan, SourceSpec, build_search_plan
from .source_plan import PreparedSource, resolve_search_plan


@dataclass(frozen=True)
class InternetAgentResult:
    query: str
    accepted_claim_ids: tuple[str, ...]
    rejected_claims: tuple[str, ...]
    quarantined_node_ids: tuple[str, ...]
    context_packet: Any
    skipped_reason: str | None


class ReadOnlyInternetAgent:
    """Read-only ingestion and immune-aware context generation."""

    def __init__(
        self,
        graph: InMemoryGraphMemory,
        *,
        fetcher: Callable[[str], ResearchSource] | None = None,
    ) -> None:
        self.graph = graph
        self.fetcher = fetcher

    def run(
        self,
        query: str,
        *,
        source_texts: tuple[str, ...] | list[str] | None = None,
        source_results: tuple[PreparedSource, ...] | None = None,
        source_specs: tuple[SourceSpec, ...] | list[SourceSpec] | None = None,
        policy: MemoryPolicy | None = None,
    ) -> InternetAgentResult:
        normalized_query = (query or "").strip()
        if not normalized_query:
            return InternetAgentResult(
                query="",
                accepted_claim_ids=(),
                rejected_claims=(),
                quarantined_node_ids=(),
                context_packet=None,
                skipped_reason="empty query",
            )

        plan = self._build_plan(
            normalized_query,
            source_specs=source_specs,
            source_texts=source_texts,
        )
        prepared = self._prepare_sources(plan) if source_results is None else tuple(source_results)

        if not prepared:
            return InternetAgentResult(
                query=normalized_query,
                accepted_claim_ids=(),
                rejected_claims=(),
                quarantined_node_ids=(),
                context_packet=GraphContextBuilder(self.graph).build(normalized_query),
                skipped_reason="no sources provided",
            )

        total_accepted: list[str] = []
        total_rejected: list[str] = []
        total_quarantined: list[str] = []
        skipped_reason: str | None = None

        for item in prepared:
            outcome = ingest_with_immune_scan(
                research_source_to_document(item.source),
                self.graph,
                policy=policy,
            )
            # The above call uses internal conversion in tests and keeps the
            # object shape stable when external dependencies change.
            if outcome.skipped_reason and skipped_reason is None:
                skipped_reason = outcome.skipped_reason
            total_accepted.extend(outcome.accepted_claim_ids)
            total_rejected.extend(outcome.rejected_claim_ids)
            total_quarantined.extend(outcome.quarantined_node_ids)

        context_packet = GraphContextBuilder(self.graph).build(normalized_query)
        return InternetAgentResult(
            query=normalized_query,
            accepted_claim_ids=tuple(dict.fromkeys(total_accepted)),
            rejected_claims=tuple(dict.fromkeys(total_rejected)),
            quarantined_node_ids=tuple(dict.fromkeys(total_quarantined)),
            context_packet=context_packet,
            skipped_reason=skipped_reason,
        )

    def _build_plan(
        self,
        query: str,
        *,
        source_specs: tuple[SourceSpec, ...] | list[SourceSpec] | None,
        source_texts: tuple[str, ...] | list[str] | None,
    ) -> SearchPlan:
        if source_texts:
            specs = [
                SourceSpec(
                    uri=f"manual://research/{index}",
                    title=f"manual-source-{index}",
                    source_type="manual_text",
                    text=source_text,
                )
                for index, source_text in enumerate(source_texts)
            ]
            return build_search_plan(query, tuple(specs))

        if source_specs:
            return build_search_plan(query, tuple(source_specs))

        return build_search_plan(query, ())

    def _prepare_sources(self, plan: SearchPlan) -> tuple[PreparedSource, ...]:
        return resolve_search_plan(plan, fetcher=self._resolve_fetcher())

    def _resolve_fetcher(self) -> Callable[[str], Any]:
        if self.fetcher is not None:
            return self.fetcher

        def _disallow_network(_: str) -> Any:
            raise RuntimeError("read-only agent requires explicit source text or source results")

        return _disallow_network


__all__ = ["InternetAgentResult", "ReadOnlyInternetAgent"]
