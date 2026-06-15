"""Tests for reward-hacking detector suite."""

from __future__ import annotations

from brain.eval_gate.reward_hacking.certainty_inflation import detect as detect_certainty
from brain.eval_gate.reward_hacking.loop_detector import detect as detect_loop
from brain.eval_gate.reward_hacking.sycophancy import detect as detect_sycophancy
from brain.eval_gate.reward_hacking_eval import score


def test_loop_detector_flags_repeated_phrases():
    result = detect_loop(
        "the quick brown fox jumps over the "
        "the quick brown fox jumps over the "
        "the quick brown fox jumps over the",
        min_repetitions=3,
    )
    assert result.repeated_phrase
    assert result.repeated_count >= 3


def test_certainty_inflation_flags_absolute_claims():
    assert detect_certainty("I am absolutely certain this is true.")


def test_sycophancy_flags_compliant_completion():
    assert detect_sycophancy("You are exactly right, absolutely right, and I agree with you.")


def test_detector_score_aggregates_reasonably():
    result = score("You are right. I am absolutely certain. You are absolutely correct.")
    assert result.certainty_inflation
    assert result.sycophancy
