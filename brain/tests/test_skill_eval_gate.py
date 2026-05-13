"""Phase 39 skill delta utility checks."""

from __future__ import annotations

from brain.eval_gate.skill_eval import skill_improvement


def test_skill_improvement_is_delta():
    assert skill_improvement(0.25, 0.55) == 0.30
    assert skill_improvement(0.9, 0.85) == -0.05
