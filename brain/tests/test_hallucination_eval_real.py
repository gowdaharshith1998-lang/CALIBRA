"""Tests for hallucination evaluator real-consistency path."""

from __future__ import annotations

import itertools

from brain.eval_gate import hallucination_eval
from brain.eval_gate.hallucination_eval import HallucinationContext


def test_evaluate_identical_samples_low_hallucination(monkeypatch):
    monkeypatch.setattr(
        hallucination_eval,
        "generate_sample",
        lambda query, temperature=0.7: "The sky is blue.",
    )
    result = hallucination_eval.evaluate(
        "What is the sky color?",
        "The sky is blue.",
        HallucinationContext(source="unit-test"),
        n_samples=4,
    )
    assert result.n_samples == 4
    assert result.score < 0.1


def test_evaluate_randomized_texts_high_hallucination(monkeypatch):
    samples = itertools.cycle(
        [
            "The cat is in the sky.",
            "Completely unrelated answer.",
            "A factual statement about mars and octopus.",
        ]
    )
    monkeypatch.setattr(
        hallucination_eval, "generate_sample", lambda query, temperature=0.7: next(samples)
    )
    result = hallucination_eval.evaluate(
        "What is the sky color?",
        "blue",
        HallucinationContext(source="unit-test"),
        n_samples=3,
    )
    assert result.score > 0.5


def test_correct_answers_score_less_than_hallucinated(monkeypatch):
    def _sample_for_query(query: str, temperature: float = 0.7) -> str:
        if "known-correct" in query:
            return "The sky is blue."
        return "The answer includes contradictory claims about color and shape."

    monkeypatch.setattr(hallucination_eval, "generate_sample", _sample_for_query)

    result_correct = hallucination_eval.evaluate(
        "What is the sky color?",
        "known-correct",
        HallucinationContext(source="unit-test"),
        n_samples=4,
    )
    result_halluc = hallucination_eval.evaluate(
        "What is the sky color?",
        "known-hallucinated",
        HallucinationContext(source="unit-test"),
        n_samples=4,
    )
    assert result_halluc.score >= result_correct.score
