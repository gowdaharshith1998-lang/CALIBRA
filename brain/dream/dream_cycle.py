"""Run one deterministic dream cycle."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory
from brain.memory_quality import detect_duplicate_claim_groups

from .contradiction_resolver import resolve_contradictions
from .dream_report import DreamReport
from .memory_consolidator import consolidate
from .skill_consolidator import consolidate_skills
from .stale_memory_detector import stale_nodes


def dream_cycle(graph: InMemoryGraphMemory) -> DreamReport:
    duplicate_groups = detect_duplicate_claim_groups(graph)
    duplicates = tuple(sorted({node_id for group in duplicate_groups for node_id in group}))

    stale = stale_nodes(graph)
    contradiction_pairs = resolve_contradictions(tuple(sorted(stale + duplicates)))

    _ = consolidate(duplicates)
    recommended: list[str] = []
    if duplicates:
        recommended.append("consolidate_duplicate_memories")
    if stale:
        recommended.append("quarantine_or_refresh_stale_nodes")
    if contradiction_pairs:
        recommended.append("review_and_isolate_contradictions")

    return DreamReport(
        duplicate_nodes=duplicates,
        stale_nodes=stale,
        contradictions=contradiction_pairs,
        consolidated_skills=consolidate_skills(()),
        recommendations=tuple(recommended),
    )
