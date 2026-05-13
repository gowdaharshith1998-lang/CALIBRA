"""Phase 34 verifier behavior."""

from __future__ import annotations

from brain.amplifier.verifier import verify_facts


def test_verifier_flags_unsupported_claims():
    result = verify_facts("graph memory", ("graph memory stores evidence", "unrelated statement"))

    assert result.supported == ("graph memory stores evidence",)
    assert result.unsupported == ("unrelated statement",)


def test_verifier_warns_when_no_query_support():
    result = verify_facts("quantum scoring", ("no mention",))

    assert result.supported == ()
    assert result.unsupported == ("no mention",)
    assert result.warnings
