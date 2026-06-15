"""Phase 5.2 — governance pipeline (three-filter pre-commit gate).

Adaptive posture: STRICT for first-extraction (hint not yet in the
network), PERMISSIVE for reinforcement (hint already exists).

Three filters compose in order:
  1. Evidence  — DIAL-KG-inspired surface-form anchoring.
  2. Logical   — contradiction / duplicate detection vs the live brain.
  3. Intent    — predicate must align with a verb in the source text.

Any REJECT vetoes the triple. Hedged ACCEPTs reduce confidence. The
single entrypoint is `apply_governance(triple, source_text, net, mode)`.
"""

from brain.governance.filters import (
    FilterResult,
    Mode,
    evidence_filter,
    intent_filter,
    logical_filter,
)
from brain.governance.pipeline import GovernanceResult, apply_governance

__all__ = [
    "Mode",
    "FilterResult",
    "evidence_filter",
    "logical_filter",
    "intent_filter",
    "apply_governance",
    "GovernanceResult",
]
