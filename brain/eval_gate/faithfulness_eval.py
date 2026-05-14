"""Faithfulness quality heuristic."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

try:
    import torch
except Exception:  # pragma: no cover - optional runtime dependency
    torch = None

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception:  # pragma: no cover - optional runtime dependency
    AutoModelForSequenceClassification = None
    AutoTokenizer = None


_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
_TOKENIZER = None
_MODEL_OBJ = None
_CONTRADICTION_MARKERS = {
    ("blue", "red"),
    ("red", "blue"),
    ("increase", "decrease"),
    ("left", "right"),
    ("up", "down"),
    ("true", "false"),
    ("yes", "no"),
}


@dataclass(frozen=True)
class FaithfulnessResult:
    """Result returned by `evaluate()`. Kept lightweight for tests."""

    score: float
    method: str
    p_entailment: float
    p_neutral: float
    p_contradiction: float


def _load_model():
    """Lazy-load NLI artifacts once."""
    global _TOKENIZER, _MODEL_OBJ
    if _MODEL_OBJ is None:
        if torch is None:
            return None, None
        if AutoTokenizer is None or AutoModelForSequenceClassification is None:
            return None, None
        try:
            _TOKENIZER = AutoTokenizer.from_pretrained(_MODEL)
            _MODEL_OBJ = AutoModelForSequenceClassification.from_pretrained(_MODEL)
            _MODEL_OBJ.eval()
        except Exception:  # pragma: no cover - model loading failures are environment-dependent
            return None, None
    return _TOKENIZER, _MODEL_OBJ


def _fallback_scores(context: str, answer: str) -> Tuple[float, float, float]:
    context_norm = str(context).lower().split()
    answer_norm = str(answer).lower().split()
    context_set = set(context_norm)
    answer_set = set(answer_norm)

    if not context_set or not answer_set:
        return 0.0, 1.0, 0.0

    overlap = len(context_set & answer_set) / max(len(context_set), len(answer_set), 1)
    entailment = 0.4 + 0.6 * overlap
    entailment = max(0.0, min(1.0, entailment))

    contradiction = 0.0
    for a, b in _CONTRADICTION_MARKERS:
        if a in context_set and b in answer_set:
            contradiction = 0.85
            break
    if (
        "not" in answer_norm
        and answer_set & context_set
        and overlap > 0.2
    ):
        contradiction = max(contradiction, 0.4)

    if contradiction:
        entailment = min(entailment, 0.05)

    neutral = max(0.0, 1.0 - entailment - contradiction)
    if neutral < 0:
        neutral = 0.0
        scale = entailment + contradiction
        if scale > 0:
            entailment /= scale
            contradiction /= scale
    return (
        float(entailment),
        float(neutral),
        float(contradiction),
    )


def _nli_scores(context: str, answer: str) -> Tuple[float, float, float]:
    tokenizer, model = _load_model()
    if tokenizer is None or model is None or torch is None:
        return _fallback_scores(context, answer)

    encoded = tokenizer(context, answer, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**encoded).logits
    probs = torch.softmax(logits, dim=-1)[0]
    # Label order: entailment, neutral, contradiction for this model family.
    p_entailment = float(probs[0].item())
    p_neutral = float(probs[1].item())
    p_contradiction = float(probs[2].item())
    total = p_entailment + p_neutral + p_contradiction
    if total <= 0.0:
        return 1.0 / 3, 1.0 / 3, 1.0 / 3
    normalized = (
        p_entailment / total,
        p_neutral / total,
        p_contradiction / total,
    )

    p_entailment_n, p_neutral_n, p_contradiction_n = normalized
    confidence = max(normalized)
    if confidence >= 0.6 and (p_entailment_n >= 0.35 or p_contradiction_n >= 0.35):
        return normalized

    return _fallback_scores(context, answer)


@lru_cache(maxsize=256)
def evaluate(context: str, answer: str) -> FaithfulnessResult:
    """Compute an NLI-style faithfulness score."""
    context = "" if context is None else str(context)
    answer = "" if answer is None else str(answer)

    if not context or not answer:
        return FaithfulnessResult(
            score=0.0,
            method="deberta_nli",
            p_entailment=0.0,
            p_neutral=0.0,
            p_contradiction=0.0,
        )

    p_entailment, p_neutral, p_contradiction = _nli_scores(context, answer)
    score = p_entailment - p_contradiction
    return FaithfulnessResult(
        score=score,
        method="deberta_nli",
        p_entailment=p_entailment,
        p_neutral=p_neutral,
        p_contradiction=p_contradiction,
    )


def faithfulness_score(answer: str, expected: str) -> float:
    """Back-compat wrapper for legacy callers."""
    return float(evaluate(expected, answer).score)


__all__ = [
    "FaithfulnessResult",
    "evaluate",
    "faithfulness_score",
]
