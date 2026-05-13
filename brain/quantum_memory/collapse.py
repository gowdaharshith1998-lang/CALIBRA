"""Collapse scored amplitudes into final context facts."""

from __future__ import annotations

from dataclasses import dataclass

from .amplitude import MemoryAmplitude


@dataclass(frozen=True)
class CollapsedContext:
    query: str
    selected_node_ids: tuple[str, ...]
    facts: tuple[str, ...]
    amplitudes: tuple[MemoryAmplitude, ...]
    rationale: str


def collapse_nodes(
    query: str,
    candidates: tuple[MemoryAmplitude, ...],
    *,
    limit: int = 8,
) -> CollapsedContext:
    ordered = tuple(sorted(candidates, key=lambda item: item.score, reverse=True))
    selected = ordered[:limit]

    # Deduplicate by snippet content; this prevents duplicated claims dominating collapse.
    facts: list[str] = []
    node_ids: list[str] = []
    for item in selected:
        if item.node_id not in node_ids:
            node_ids.append(item.node_id)
        if item.snippet and item.snippet not in facts:
            facts.append(item.snippet)

    rationale_parts = ["score-ranked quantum collapse"]
    if not selected:
        rationale_parts.append("no candidates")
    else:
        rationale_parts.append(f"top_score={selected[0].score:.4f}")

    return CollapsedContext(
        query=query,
        selected_node_ids=tuple(node_ids),
        facts=tuple(facts[:limit]),
        amplitudes=selected,
        rationale="; ".join(rationale_parts),
    )
