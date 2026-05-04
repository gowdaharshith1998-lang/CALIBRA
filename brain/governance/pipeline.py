"""Phase 5.2 — governance pipeline composition.

`apply_governance` runs evidence → logical → intent in order. Any REJECT
vetoes. Hedged ACCEPTs propagate the lowest-confidence hedge of the run
(min over filters that fired one).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from brain.governance.filters import (
    Mode,
    FilterResult,
    evidence_filter,
    logical_filter,
    intent_filter,
)
from brain.extraction.base import Triple

if TYPE_CHECKING:
    from brain.core.hierarchy import HierarchicalNetwork


@dataclass
class GovernanceResult:
    """Outcome of `apply_governance`.

    Attributes:
        accept: True iff every filter accepted.
        hedged_confidence: lowest hedged confidence reported by any filter,
            or None if no filter hedged. Drainer/observe_text overwrites
            triple.confidence with this before commit.
        reason: human-readable explanation. On reject, this is the reason
            from the vetoing filter.
        filter: name of the filter that vetoed (None on accept).
    """
    accept: bool
    hedged_confidence: Optional[float] = None
    reason: str = ""
    filter: Optional[str] = None


def apply_governance(
    triple: Triple,
    source_text: str,
    net: "HierarchicalNetwork",
    mode: Mode,
    conversation_history: Optional[str] = None,
) -> GovernanceResult:
    """Run the three filters in order. First REJECT vetoes.

    Hedged confidences from multiple filters are combined by taking the
    minimum (most conservative). If no filter hedges, hedged_confidence
    is left None so callers know to leave the triple untouched.
    """
    stages: list[tuple[str, FilterResult]] = []

    ev = evidence_filter(triple, source_text, mode)
    stages.append(("evidence", ev))
    if not ev.accept:
        return GovernanceResult(
            accept=False, reason=ev.reason, filter="evidence"
        )

    lg = logical_filter(triple, net, mode)
    stages.append(("logical", lg))
    if not lg.accept:
        return GovernanceResult(
            accept=False, reason=lg.reason, filter="logical"
        )

    it = intent_filter(triple, source_text, conversation_history, mode)
    stages.append(("intent", it))
    if not it.accept:
        return GovernanceResult(
            accept=False, reason=it.reason, filter="intent"
        )

    hedges = [s.hedged_confidence for _, s in stages if s.hedged_confidence is not None]
    hedged = min(hedges) if hedges else None

    reasons = "; ".join(f"{name}: {res.reason}" for name, res in stages)
    return GovernanceResult(
        accept=True,
        hedged_confidence=hedged,
        reason=reasons,
        filter=None,
    )
