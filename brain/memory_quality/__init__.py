"""Memory quality report and compaction helpers."""

from .duplicate_detector import DuplicateGroup, detect_duplicate_claim_groups, detect_duplicate_nodes_by_text
from .weak_claims import WeakClaim, detect_weak_claims, weak_node_ids
from .compaction import CompactionAction, compact_memory
from .memory_quality_report import MemoryQualityReport, run_memory_quality_report

__all__ = [
    "DuplicateGroup",
    "WeakClaim",
    "CompactionAction",
    "MemoryQualityReport",
    "compact_memory",
    "detect_duplicate_claim_groups",
    "detect_duplicate_nodes_by_text",
    "detect_weak_claims",
    "run_memory_quality_report",
    "weak_node_ids",
]
