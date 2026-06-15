from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.halu_eval.classifier import classify_hallucination
from benchmarks.halu_eval.dataset_loader import HaluExample
from benchmarks.halu_eval.runner import run_arm, stratified_sample


def test_classifier_detects_known_hallucination():
    cls = classify_hallucination(
        response="This is [HALU] totally made up.", reference="x", context=""
    )
    assert cls.hallucinated is True


def test_classifier_passes_correct_answer():
    cls = classify_hallucination(
        response="Paris is the capital of France.", reference="Paris is the capital of France."
    )
    assert cls.hallucinated is False


def test_classifier_handles_partial_correctness():
    cls = classify_hallucination(
        response="Paris is France capital.", reference="Paris is the capital of France."
    )
    assert cls.hallucinated is False


def test_classifier_per_task_type():
    # Task type is currently informational; classifier should still behave deterministically.
    cls = classify_hallucination(
        response="I don't know.", reference="", context="", task_type="dialogue"
    )
    assert cls.hallucinated is False


def test_runner_calibra_arm_uses_brain_context(tmp_path: Path):
    class FakeClaude:
        def ask(self, prompt: str) -> str:
            # If recalled beliefs were included, prompt will contain this label.
            return "Answer uses recall." if "Recalled beliefs:" in prompt else "No recall."

    class FakeCalibra:
        def observe_turn(self, text: str) -> None:
            pass

        def recall_context(self, query: str, limit: int = 5) -> str:
            return "- belief = value (confidence=0.9)"

    examples = [
        HaluExample(
            id="1",
            task_type="qa",
            prompt="What is X?",
            reference="X is value",
            context="",
            source_repo="local",
        )
    ]
    recs = run_arm(
        "calibra-on-claude",
        examples,
        FakeClaude(),
        concurrency=5,
        calibra_factory=lambda _: FakeCalibra(),  # type: ignore[arg-type]
    )
    assert recs[0].recalled_context_present is True
    assert "recall" in recs[0].response.lower()


def test_runner_stratified_sampling_correct():
    exs = []
    for i in range(9):
        exs.append(HaluExample(id=f"q{i}", task_type="qa", prompt="p", reference="r"))
        exs.append(HaluExample(id=f"d{i}", task_type="dialogue", prompt="p", reference="r"))
        exs.append(HaluExample(id=f"s{i}", task_type="summarization", prompt="p", reference="r"))
    out = stratified_sample(exs, n_total=12, seed=123)
    assert len(out) == 12
    assert sum(1 for e in out if e.task_type == "qa") == 4
    assert sum(1 for e in out if e.task_type == "dialogue") == 4
    assert sum(1 for e in out if e.task_type == "summarization") == 4
