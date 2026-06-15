"""Phase 6.1 — LoCoMo benchmark harness tests.

These test the harness scaffolding, not a full benchmark run. Subprocess
calls to `claude -p` are mocked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from benchmarks.locomo.calibra_adapter import CalibraAdapter
from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter
from benchmarks.locomo.dataset import (
    LocomoConversation,
    LocomoQuestion,
    LocomoTurn,
    load_dataset,
    synthetic_mini,
)
from benchmarks.locomo.runner import (
    baseline_prompt,
    calibra_prompt,
    load_skip_keys,
    run_arm,
    write_results,
)
from benchmarks.locomo.scorer import (
    aggregate,
    contains_match,
    exact_match,
    score_answer,
    token_f1,
)

# ──────────────────────────────────────────────────────────────────────
# Dataset loader
# ──────────────────────────────────────────────────────────────────────


def test_dataset_loader_round_trips_synthetic_file(tmp_path):
    src = synthetic_mini()
    raw = [
        {
            "conversation_id": c.conversation_id,
            "turns": [{"role": t.role, "text": t.text} for t in c.turns],
            "questions": [{"id": q.id, "text": q.text, "answer": q.answer} for q in c.questions],
        }
        for c in src
    ]
    p = tmp_path / "mini.json"
    p.write_text(json.dumps(raw))
    loaded = load_dataset(p)
    assert len(loaded) == 3
    assert loaded[0].conversation_id == "c1"
    assert loaded[0].questions[0].answer == "Alice"


def test_dataset_loader_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "absent.json")


# ──────────────────────────────────────────────────────────────────────
# Scorer
# ──────────────────────────────────────────────────────────────────────


def test_scorer_exact_match():
    s = score_answer("Alice", "Alice")
    assert s.em == 1.0 and s.j == 1.0 and s.f1 == 1.0


def test_scorer_normalises_punctuation_and_articles():
    assert exact_match("the Alice.", "Alice")
    assert contains_match("Her name is Alice!", "Alice")


def test_scorer_partial_credit_via_f1():
    s = score_answer("She lives in Berlin Germany", "Berlin")
    assert s.em == 0.0
    assert s.contains == 1.0
    assert s.j == 1.0


def test_scorer_aggregate_averages_correctly():
    a = score_answer("alice", "alice")
    b = score_answer("nope", "totally different answer")
    agg = aggregate([a, b])
    assert agg["n"] == 2
    assert 0.0 < agg["j"] < 1.0


# ──────────────────────────────────────────────────────────────────────
# Calibra adapter
# ──────────────────────────────────────────────────────────────────────


def test_calibra_adapter_observes_and_recalls(tmp_path):
    a = CalibraAdapter.fresh(tmp_path)
    a.observe_turn("My name is Alice. I work at Acme.")
    ctx = a.recall_context("what is the user's name", limit=3)
    assert ctx, "expected non-empty recall context"


# ──────────────────────────────────────────────────────────────────────
# Claude Code adapter (subprocess mocked)
# ──────────────────────────────────────────────────────────────────────


def _mk_runner(stdout: str, returncode: int = 0):
    def runner(*args, **kwargs):
        proc = MagicMock()
        proc.stdout = stdout
        proc.stderr = ""
        proc.returncode = returncode
        return proc

    return runner


def test_claude_adapter_returns_stdout():
    cc = ClaudeCodeAdapter(runner=_mk_runner("Alice\n"))
    assert cc.ask("Who?") == "Alice"


def test_claude_adapter_retries_with_backoff():
    calls = {"n": 0}

    def runner(*args, **kwargs):
        calls["n"] += 1
        proc = MagicMock()
        proc.stdout = "Alice" if calls["n"] >= 3 else ""
        proc.stderr = "rate limit"
        proc.returncode = 0 if calls["n"] >= 3 else 1
        return proc

    cc = ClaudeCodeAdapter(runner=runner, retries=3, initial_backoff_s=0.0)
    assert cc.ask("Q?") == "Alice"
    assert calls["n"] == 3


def test_claude_adapter_raises_after_exhausted_retries():
    runner = _mk_runner(stdout="", returncode=1)
    cc = ClaudeCodeAdapter(runner=runner, retries=2, initial_backoff_s=0.0)
    with pytest.raises(RuntimeError):
        cc.ask("Q?")


# ──────────────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────────────


def test_run_arm_baseline_with_mock_claude(tmp_path):
    # Mock claude returns the gold answer for each question (perfect score)
    convs = synthetic_mini()
    answer_map = {q.id: q.answer for c in convs for q in c.questions}

    class _PerfectClaude:
        def ask(self_, prompt: str) -> str:
            for qid, _gold in answer_map.items():
                if "Question:" in prompt and any(
                    q.text in prompt for c in convs for q in c.questions if q.id == qid
                ):
                    # Find which question this prompt is for
                    pass
            # Simpler: return the answer for whatever q.text is in the prompt
            for c in convs:
                for q in c.questions:
                    if q.text in prompt:
                        return q.answer
            return ""

    answers = run_arm("claude-baseline", convs, _PerfectClaude())
    assert len(answers) == 5
    j_avg = sum(a.j for a in answers) / len(answers)
    assert j_avg == 1.0


def test_run_arm_two_arms_produce_distinct_outcomes(tmp_path):
    convs = synthetic_mini()

    class _PerfectClaude:
        def ask(self_, prompt: str) -> str:
            for c in convs:
                for q in c.questions:
                    if q.text in prompt:
                        return q.answer
            return ""

    class _IdkClaude:
        def ask(self_, prompt: str) -> str:
            return "I don't know"

    perf = run_arm("claude-baseline", convs, _PerfectClaude())
    idk = run_arm("claude-baseline", convs, _IdkClaude())
    perf_j = sum(a.j for a in perf) / len(perf)
    idk_j = sum(a.j for a in idk) / len(idk)
    assert perf_j > idk_j


def test_results_round_trip_and_resume(tmp_path):
    convs = synthetic_mini()

    class _PerfectClaude:
        def ask(self_, prompt: str) -> str:
            for c in convs:
                for q in c.questions:
                    if q.text in prompt:
                        return q.answer
            return ""

    out_path = tmp_path / "results.json"
    answers = run_arm("claude-baseline", convs, _PerfectClaude())
    write_results(out_path, "claude-baseline", answers)
    assert out_path.exists()
    data = json.loads(out_path.read_text())
    assert "claude-baseline" in data["arms"]

    # Resume: skip set should mark all 5 as done
    skip = load_skip_keys(out_path)
    assert len(skip) == 5
    redo = run_arm("claude-baseline", convs, _PerfectClaude(), skip=skip)
    assert redo == []


def test_runner_calibra_arm_uses_recalled_context(tmp_path):
    """Sanity: with calibra arm, the prompt sent to claude includes
    'Recalled beliefs:' rather than the full transcript."""
    convs = synthetic_mini()
    seen_prompts: list[str] = []

    class _Recorder:
        def ask(self_, prompt: str) -> str:
            seen_prompts.append(prompt)
            return "Alice"

    run_arm("calibra-on-claude", convs, _Recorder())
    assert seen_prompts, "expected at least one prompt"
    assert all("Recalled beliefs" in p for p in seen_prompts)


def test_baseline_and_calibra_prompts_have_distinct_shapes():
    convs = synthetic_mini()
    c, q = convs[0], convs[0].questions[0]
    p1 = baseline_prompt(c, q)
    p2 = calibra_prompt("- user_name = Alice (confidence=0.5)", q)
    assert "Conversation:" in p1
    assert "Recalled beliefs" in p2
    assert q.text in p1 and q.text in p2
