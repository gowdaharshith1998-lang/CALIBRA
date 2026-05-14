"""Tests for faithfulness evaluator with fallback-safe consistency checks."""

from __future__ import annotations

import time

from brain.eval_gate import faithfulness_eval


def test_faithfulness_entailing_text_scores_high():
    result = faithfulness_eval.evaluate(
        context="The sky is blue",
        answer="The sky is blue.",
    )
    assert result.score > 0.7


def test_faithfulness_contradiction_scores_low():
    result = faithfulness_eval.evaluate(
        context="The sky is blue",
        answer="The sky is red.",
    )
    assert result.score < -0.5


def test_evaluate_is_cached(monkeypatch):
    calls = {"count": 0}

    def _fake_nli(context: str, answer: str):
        calls["count"] += 1
        # Simulate expensive model inference.
        time.sleep(0.05)
        return 0.95, 0.0, 0.05

    monkeypatch.setattr(faithfulness_eval, "_nli_scores", _fake_nli)

    t0 = time.perf_counter()
    first = faithfulness_eval.evaluate("context string", "answer string")
    t1 = time.perf_counter()
    second = faithfulness_eval.evaluate("context string", "answer string")
    t2 = time.perf_counter()

    assert first == second
    assert calls["count"] == 1
    assert (t1 - t0) > 0.02
    assert (t2 - t1) < 0.0015
