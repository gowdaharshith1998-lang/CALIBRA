"""Deduplication helpers for research claim ingestion."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

from brain.graph_memory import InMemoryGraphMemory


def _normalized(text: str) -> str:
    return " ".join(text.strip().lower().split())


def normalize_claim_text(text: str) -> str:
    return _normalized(text)


def _update_existing_node(graph: InMemoryGraphMemory, node) -> None:
    existing = graph.get_node(node.id)
    if existing is None:
        return
    if existing.text != node.text:
        existing.text = node.text
    node_confidence = getattr(node, "confidence", existing.confidence)
    node_trust = getattr(node, "trust", existing.trust)
    if existing.confidence < node_confidence:
        existing.confidence = node_confidence
    if existing.trust < node_trust:
        existing.trust = node_trust
    node_source_ids = tuple(getattr(node, "source_ids", ()))
    if node_source_ids:
        existing.source_ids = tuple(sorted(set(existing.source_ids + node_source_ids)))
    merged_metadata = dict(existing.metadata or {})
    merged_metadata.update(dict(node.metadata or {}))
    existing.metadata = merged_metadata
    existing.updated_at = datetime.now(timezone.utc)


def dedupe_claims(
    graph: InMemoryGraphMemory,
    claim_nodes: Iterable,
) -> tuple[list, list[str], list[str]]:
    """Deduplicate claim nodes before writing.

    Returns ``(kept_claim_nodes, updated_ids, skipped_ids)``.
    """

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    kept: list = []
    updated_ids: list[str] = []
    skipped_ids: list[str] = []

    existing_text_map: dict[str, str] = {}
    for node in graph.all_nodes():
        if node.node_type != "belief":
            continue
        existing_text_map[normalize_claim_text(node.text)] = node.id

    for claim in claim_nodes:
        claim_id = claim.id
        candidate_text = _normalized(claim.text)

        if claim_id in seen_ids or candidate_text in seen_texts:
            skipped_ids.append(claim_id)
            continue
        if candidate_text in existing_text_map and existing_text_map[candidate_text] != claim_id:
            skipped_ids.append(claim_id)
            continue

        existing = graph.get_node(claim_id)
        if existing is not None:
            # Keep node count stable and update evidence metadata in place.
            _update_existing_node(graph, claim)
            updated_ids.append(claim_id)
            seen_ids.add(claim_id)
            seen_texts.add(candidate_text)
            skipped_ids.append(claim_id)
            continue

        seen_ids.add(claim_id)
        seen_texts.add(candidate_text)
        kept.append(claim)

    return kept, updated_ids, skipped_ids


def dedupe_sources(graph: InMemoryGraphMemory, source_id: str) -> bool:
    """Return True when a source id was already ingested once."""

    return graph.get_node(f"evidence-{source_id}") is not None


__all__ = [
    "dedupe_claims",
    "dedupe_sources",
    "normalize_claim_text",
]
