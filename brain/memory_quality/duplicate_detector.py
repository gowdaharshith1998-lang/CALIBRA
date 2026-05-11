"""Duplicate detection helpers for graph memory quality checks."""

from __future__ import annotations

from dataclasses import dataclass

from brain.graph_memory import InMemoryGraphMemory


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def normalize_text_for_duplicates(text: str) -> str:
    return _normalize_text(text)


@dataclass(frozen=True)
class DuplicateGroup:
    node_ids: tuple[str, ...]


def detect_duplicate_claim_groups(graph: InMemoryGraphMemory) -> tuple[tuple[str, ...], ...]:
    buckets: dict[str, list[str]] = {}
    for node in sorted(graph.all_nodes(), key=lambda item: item.id):
        if node.node_type != "belief":
            continue
        normalized = normalize_text_for_duplicates(node.text)
        if not normalized:
            continue
        buckets.setdefault(normalized, []).append(node.id)

    groups: list[tuple[str, ...]] = []
    for node_ids in buckets.values():
        if len(node_ids) <= 1:
            continue
        groups.append(tuple(sorted(node_ids)))

    groups.sort(key=lambda group: group[0])
    return tuple(groups)


def detect_duplicate_nodes_by_text(graph: InMemoryGraphMemory) -> dict[str, tuple[str, ...]]:
    """Return normalized text -> node ids for duplicated claim text."""

    buckets: dict[str, list[str]] = {}
    for node in sorted(graph.all_nodes(), key=lambda item: item.id):
        if node.node_type != "belief":
            continue
        normalized = normalize_text_for_duplicates(node.text)
        if not normalized:
            continue
        buckets.setdefault(normalized, []).append(node.id)

    duplicates: dict[str, tuple[str, ...]] = {}
    for normalized, node_ids in buckets.items():
        if len(node_ids) > 1:
            duplicates[normalized] = tuple(sorted(node_ids))
    return duplicates


__all__ = [
    "DuplicateGroup",
    "detect_duplicate_claim_groups",
    "detect_duplicate_nodes_by_text",
    "normalize_text_for_duplicates",
]
