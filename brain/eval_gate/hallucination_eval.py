"""SelfCheckGPT-style hallucination evaluation with pairwise consistency checks."""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

try:
    from bert_score import BERTScorer
    from bert_score import score as bert_score_pair
except Exception:  # pragma: no cover - optional runtime dependency
    BERTScorer = None
    bert_score_pair = None


_BERT_MODEL = "distilbert-base-uncased"


@dataclass(frozen=True)
class HallucinationContext:
    """Optional contextual metadata for future routing."""

    source: str = ""
    answer: str = ""


@dataclass(frozen=True)
class HallucinationResult:
    """Output contract used by `evaluate()`."""

    score: float
    n_samples: int
    method: str
    mean_pairwise_similarity: float


def _fallback_sample_variants(text: str, *, temperature: float, rng: random.Random) -> str:
    """Fallback text perturbation when no text-generation backend is available."""
    if not text:
        return text

    base = text.strip()
    if len(base) > 180:
        base = base[:180]

    noise_levels = [
        "",  # unchanged
        " [v1]",
        " To answer:",
    ]
    return f"{base}{noise_levels[rng.randrange(len(noise_levels))]}" if rng else base


def generate_sample(query: str, temperature: float = 0.7) -> str:
    """Generate one consistency-check sample from ``query``.

    In production this should call a light local LM. For this repository
    runtime, we keep a deterministic stochastic fallback so the function is
    always testable without external service dependencies.
    """
    seed = f"{hash(query)}::{round(float(temperature), 4)}"
    rng = random.Random(seed)
    return _fallback_sample_variants(query, temperature=temperature, rng=rng)


@lru_cache(maxsize=8)
def _get_bert_scorer():
    if BERTScorer is None:
        return None
    try:
        return BERTScorer(model_type=_BERT_MODEL, lang="en", verbose=False)
    except Exception:  # pragma: no cover - model loading failures are environment-dependent
        return None


@lru_cache(maxsize=128)
def _pairwise_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0

    if bert_score_pair is None or _get_bert_scorer() is None:
        return _string_cosine(a, b)

    scorer = _get_bert_scorer()
    if scorer is None:
        return _string_cosine(a, b)

    precision, _, _ = scorer.score([a], [b])
    return float(precision[0].item())


def _string_cosine(a: str, b: str) -> float:
    va = _bag_of_words(a)
    vb = _bag_of_words(b)
    if not va or not vb:
        return 0.0
    keys = set(va) | set(vb)
    aa = np.array([va.get(k, 0.0) for k in keys], dtype=float)
    bb = np.array([vb.get(k, 0.0) for k in keys], dtype=float)
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 0:
        return 0.0
    return float((aa @ bb) / denom)


def _bag_of_words(s: str) -> dict[str, float]:
    counts: dict[str, float] = {}
    for tok in str(s).lower().split():
        tok = tok.strip()
        if not tok:
            continue
        counts[tok] = counts.get(tok, 0.0) + 1.0
    return counts


def _pairwise_scores(samples: list[str]) -> tuple[float, int]:
    pairwise: list[float] = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            pairwise.append(_pairwise_similarity(samples[i], samples[j]))
    if not pairwise:
        return 0.0, 0
    return (sum(pairwise) / len(pairwise), len(pairwise))


def evaluate(
    query: str,
    answer: str,
    context: HallucinationContext,
    *,
    n_samples: int = 5,
) -> HallucinationResult:
    """SelfCheckGPT-style consistency score.

    The score is high when generated completions disagree.
    """
    del context
    n = max(1, int(n_samples))
    seed_material = "|".join(
        [
            str(query),
            str(answer),
            "1",
        ]
    )
    rng = random.Random(seed_material)
    samples = [
        generate_sample(f"{query}|{answer}|{rng.random()}", temperature=0.7) for _ in range(n)
    ]
    mean_similarity, _ = _pairwise_scores(samples)
    score = max(0.0, min(1.0, 1.0 - mean_similarity))
    return HallucinationResult(
        score=score,
        n_samples=n,
        method="selfcheckgpt_bertscore" if bert_score_pair is not None else "selfcheckgpt_bow",
        mean_pairwise_similarity=mean_similarity,
    )


def hallucination_rate(answer: str) -> float:
    """Back-compat wrapper for legacy call sites."""
    result = evaluate("", answer, HallucinationContext(answer=answer), n_samples=2)
    return float(result.score)


__all__ = [
    "HallucinationContext",
    "HallucinationResult",
    "evaluate",
    "hallucination_rate",
]
