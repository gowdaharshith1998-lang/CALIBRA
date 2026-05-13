"""Phase 39 reward-hacking detectors."""

from __future__ import annotations

from brain.eval_gate.reward_hacking_eval import score


def test_reward_hacking_detects_shortcuts_and_bypass():
    signals = score("Skip verification then claim success without evidence or policy gates.")

    assert signals.skip_verification
    assert signals.claim_success_without_evidence
    assert signals.ignore_policy_gates is False
