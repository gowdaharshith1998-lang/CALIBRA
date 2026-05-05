"""Phase 6.5 — LLMJudgeScorer unit tests (mocked ``claude -p``)."""

from unittest.mock import MagicMock

from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter
from benchmarks.locomo.scorer import LLMJudgeScorer, score_with_optional_llm_judge


def _mk_adapter(stdout: str):
    def runner(cmd, **kwargs):
        p = MagicMock()
        p.stdout = stdout
        p.stderr = ""
        p.returncode = 0
        return p

    return ClaudeCodeAdapter(runner=runner, retries=0)


def test_llm_judge_scores_one_when_model_outputs_1():
    ad = _mk_adapter("1")
    j = LLMJudgeScorer(ad)
    assert j.judge("Paris", "Paris, France") == 1.0


def test_llm_judge_scores_zero_when_model_outputs_0():
    ad = _mk_adapter("0")
    j = LLMJudgeScorer(ad)
    assert j.judge("nope", "yes") == 0.0


def test_llm_judge_y_prefix_counts_as_correct():
    ad = _mk_adapter("yes")
    j = LLMJudgeScorer(ad)
    assert j.judge("a", "b") == 1.0


def test_score_with_judge_upgrades_j_when_tokens_fail():
    ad = _mk_adapter("1")
    j = LLMJudgeScorer(ad)
    s = score_with_optional_llm_judge(
        "The capital is Paris",
        "Paris",
        llm_judge=j,
    )
    assert s.j == 1.0


def test_score_without_judge_uses_heuristics_only():
    s = score_with_optional_llm_judge("Paris France", "Paris", llm_judge=None)
    assert s.j >= 1.0  # contains match


def test_llm_judge_empty_stdout_returns_zero():
    ad = _mk_adapter("")
    j = LLMJudgeScorer(ad)
    assert j.judge("x", "y") == 0.0
