"""Phase 6.5 — equalized methodology helpers."""

from benchmarks.locomo.dataset import synthetic_mini
from benchmarks.locomo.methodology import (
    equalized_calibra_prompt,
    format_transcript,
)


def test_format_transcript_includes_roles():
    convs = synthetic_mini()
    t = format_transcript(convs[0])
    assert "user:" in t.lower() or "User:" in t


def test_equalized_prompt_contains_transcript_and_question():
    convs = synthetic_mini()
    c, q = convs[0], convs[0].questions[0]
    p = equalized_calibra_prompt(c, "- foo = bar", q)
    assert "Conversation (full transcript)" in p
    assert "Retrieved beliefs" in p
    assert q.text in p


def test_equalized_prompt_empty_recall_uses_none_placeholder():
    convs = synthetic_mini()
    c, q = convs[0], convs[0].questions[0]
    p = equalized_calibra_prompt(c, "", q)
    assert "(none)" in p


def test_equalized_differs_from_baseline_shape():
    from benchmarks.locomo.runner import baseline_prompt

    convs = synthetic_mini()
    c, q = convs[0], convs[0].questions[0]
    eq = equalized_calibra_prompt(c, "recall block", q)
    bl = baseline_prompt(c, q)
    assert "Retrieved beliefs" in eq
    assert "Conversation:" in bl
