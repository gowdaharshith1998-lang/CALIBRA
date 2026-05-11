"""High-level deterministic quality report for memory graph compaction."""

from __future__ import annotations

from dataclasses import dataclass

from brain.graph_memory import InMemoryGraphMemory

from .compaction import CompactionAction, compact_memory
from .duplicate_detector import detect_duplicate_claim_groups
from .weak_claims import weak_node_ids


@dataclass(frozen=True)
class MemoryQualityReport:
    duplicate_groups: tuple[tuple[str, ...], ...]
    weak_node_ids: tuple[str, ...]
    recommended_actions: tuple[CompactionAction, ...]


def run_memory_quality_report(graph: InMemoryGraphMemory) -> MemoryQualityReport:
    duplicates = detect_duplicate_claim_groups(graph)
    weak = weak_node_ids(graph)
    actions = compact_memory(graph)
    return MemoryQualityReport(
        duplicate_groups=duplicates,
        weak_node_ids=weak,
        recommended_actions=actions,
    )


__all__ = ["MemoryQualityReport", "run_memory_quality_report"]
