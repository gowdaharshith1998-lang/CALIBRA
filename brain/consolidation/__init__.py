"""Phase 5.7 — belief consolidation.

Periodic union-find clustering on pairwise belief similarity. Each cluster
collapses to a canonical (highest reliability × confidence); object
distributions merge, n_confirmed / n_contradicted / n_updates sum,
duplicates are removed.

Inspired by hippocampal replay literature: Diekelmann & Born (2010); Nadim
& Bergel (2024).
"""

from brain.consolidation.consolidator import (
    ConsolidationReport,
    consolidate_brain,
)

__all__ = ["ConsolidationReport", "consolidate_brain"]
