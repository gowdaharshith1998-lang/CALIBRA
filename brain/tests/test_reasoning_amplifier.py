"""Phase 34 end-to-end reasoning amplifier checks."""

from __future__ import annotations

from brain.amplifier.reasoning_packet import ReasoningPacket
from brain.amplifier.synthesizer import _clean_repeated_output, synthesize


def _packet(
    query: str, facts: tuple[str, ...], *, warnings: tuple[str, ...] = ()
) -> ReasoningPacket:
    return ReasoningPacket(
        query=query,
        facts=facts,
        skills=("graph_synthesis",),
        evidence_node_ids=(),
        belief_node_ids=(),
        uncertainty=0.3,
        source_count=len(facts),
        warnings=warnings,
    )


def test_amplifier_governance_path_generates_governance_answer():
    answer, _ = synthesize(
        _packet("governed automation policy", ("automation must be approved",), warnings=())
    )

    assert "Governed answer for governed automation policy" in answer
    assert "approval" in answer


def test_amplifier_abstains_on_empty_context():
    answer, metadata = synthesize(_packet("any query", ()))
    assert "abstain" in answer.lower()
    assert metadata["unsupported"] == ()


def test_repeated_output_is_cleaned():
    cleaned = _clean_repeated_output("repeat. repeat. repeat. final.")
    assert cleaned == "repeat. final."
