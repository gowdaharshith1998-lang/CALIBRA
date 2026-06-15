from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from benchmarks.seek.dataset_loader import SeekExample
from benchmarks.seek.runner import run_arm
from benchmarks.seek.scorer import (
    SeekScores,
    calibration_alignment_score,
    evidence_recovery_score,
    grounded_reasoning_score,
    score_item,
)


def test_grounded_reasoning_score():
    s = grounded_reasoning_score(
        reasoning="Paris is the capital of France per the evidence.",
        evidence=["France's capital is Paris."],
    )
    assert 0.2 <= s <= 1.0


def test_evidence_recovery_score():
    s = evidence_recovery_score(
        recovered_evidence=["France capital Paris", "other"],
        gold_evidence=["France capital Paris"],
    )
    assert s == 1.0


def test_calibration_alignment_score():
    assert calibration_alignment_score(response="KNOW: Paris.", has_supporting_evidence=True) == 1.0
    assert (
        calibration_alignment_score(
            response="UNKNOWN: not enough info.", has_supporting_evidence=False
        )
        == 1.0
    )


def test_combined_score_aggregation():
    scores = SeekScores(grounded_reasoning=0.3, evidence_recovery=0.6, calibration_alignment=0.9)
    assert scores.combined == pytest.approx((0.3 + 0.6 + 0.9) / 3.0)


def test_scorer_handles_no_evidence_provided():
    scores = score_item(
        reasoning="I have no evidence.",
        response="UNKNOWN: I don't know.",
        recovered_evidence=[],
        gold_evidence=[],
    )
    assert 0.0 <= scores.combined <= 1.0


def test_scorer_handles_unknown_answer():
    scores = score_item(
        reasoning="Not enough evidence to conclude.",
        response="UNKNOWN: cannot answer.",
        recovered_evidence=[],
        gold_evidence=["some gold evidence exists"],
    )
    # With no recovery and evidence exists, alignment prefers UNKNOWN.
    assert scores.calibration_alignment >= 0.7


def test_runner_calibra_arm_marks_unknown_explicitly(tmp_path: Path):
    class FakeClaude:
        def ask(self, prompt: str) -> str:
            return "I don't know."

    class FakeCalibra:
        def __init__(self) -> None:
            self._observed: list[str] = []

        def observe_turn(self, text: str) -> None:
            self._observed.append(text)

        def recall_context(self, query: str, limit: int = 5) -> str:
            return ""  # force no recall

    examples = [
        SeekExample(id="1", question="Q?", answer="A", evidence=[], domain="x", source_repo="local")
    ]
    recs = run_arm(
        "calibra-on-claude",
        examples,
        FakeClaude(),
        concurrency=5,
        calibra_factory=lambda _: FakeCalibra(),  # type: ignore[arg-type]
    )
    assert recs[0].arm == "calibra-on-claude"
    assert "UNKNOWN" in recs[0].response.upper()


def test_runner_concurrent_dispatch():
    # Ensure the hard cap is enforced by run_arm
    class FakeClaude:
        def ask(self, prompt: str) -> str:
            return "KNOW: ok"

    examples = [
        SeekExample(id=str(i), question="Q", answer="A", evidence=[], domain="d") for i in range(3)
    ]
    with pytest.raises(ValueError):
        run_arm("claude-baseline", examples, FakeClaude(), concurrency=4)
