"""Phase 34 context collapse behavior."""

from __future__ import annotations

from brain.amplifier.context_collapse import collapse_context
from brain.amplifier.reasoning_packet import ReasoningPacket


def _packet(*facts: str) -> ReasoningPacket:
    return ReasoningPacket(
        query="what is graph memory",
        facts=facts,
        skills=(),
        evidence_node_ids=(),
        belief_node_ids=(),
        uncertainty=0.2,
        source_count=len(facts),
        warnings=(),
    )


def test_collapse_removes_duplicates_and_noise():
    packet = _packet("fact one", "fact one", "none", "N/A", "")
    collapsed = collapse_context(packet)

    assert collapsed == ("fact one",)


def test_collapse_retains_relevant_limit_order():
    packet = _packet(
        "first fact",
        "second fact",
        "third fact",
        "fourth fact",
        "fifth fact",
    )
    collapsed = collapse_context(packet, limit=3)

    assert collapsed == ("first fact", "second fact", "third fact")
