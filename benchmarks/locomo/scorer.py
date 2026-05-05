"""LoCoMo scorer — F1 + exact-match + lightweight semantic equivalence.

Follows the LoCoMo paper convention (token F1 against reference) and
adds a J-score (exact-match ∨ substring containment ∨ token-F1≥0.5).
Semantic equivalence is intentionally cheap (lowercase + token overlap)
so the scorer doesn't depend on an LLM call. A heavier semantic-judge
arm can be plugged in later via the `judge` callback.
"""

from __future__ import annotations
import re
import string
from dataclasses import dataclass
from typing import Callable, Optional


_PUNCT = re.compile(r"[%s]" % re.escape(string.punctuation))
_WS = re.compile(r"\s+")


def _normalize(s: str) -> str:
    s = s.lower()
    s = _PUNCT.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    # Drop trivial articles
    return " ".join(t for t in s.split() if t not in {"a", "an", "the"})


def _tokens(s: str) -> list[str]:
    return _normalize(s).split()


def exact_match(pred: str, gold: str) -> bool:
    return _normalize(pred) == _normalize(gold)


def contains_match(pred: str, gold: str) -> bool:
    """Gold is contained as a substring of pred (after normalisation)."""
    return _normalize(gold) in _normalize(pred)


def token_f1(pred: str, gold: str) -> float:
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return 0.0
    common = {}
    for t in p:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    for t in g:
        if common.get(t, 0) > 0:
            overlap += 1
            common[t] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(g)
    return 2 * precision * recall / (precision + recall)


@dataclass
class Score:
    em: float       # 1.0 if exact match else 0.0
    contains: float
    f1: float
    j: float        # combined "judge" score in [0,1]
    pred: str
    gold: str


def score_answer(
    pred: str,
    gold: str,
    *,
    judge: Optional[Callable[[str, str], float]] = None,
) -> Score:
    """Score a single (prediction, ground truth) pair.

    j = 1.0 if exact OR substring OR f1 >= 0.5 OR judge says so.
    """
    em = 1.0 if exact_match(pred, gold) else 0.0
    contains = 1.0 if contains_match(pred, gold) else 0.0
    f1 = token_f1(pred, gold)
    if em or contains or f1 >= 0.5:
        j = 1.0
    elif judge is not None:
        j = float(judge(pred, gold))
    else:
        j = 0.0
    return Score(em=em, contains=contains, f1=f1, j=j, pred=pred, gold=gold)


def aggregate(scores: list[Score]) -> dict:
    if not scores:
        return {"n": 0, "em": 0.0, "f1": 0.0, "j": 0.0}
    return {
        "n": len(scores),
        "em": sum(s.em for s in scores) / len(scores),
        "f1": sum(s.f1 for s in scores) / len(scores),
        "j": sum(s.j for s in scores) / len(scores),
    }


def bootstrap_ci(
    values: list[float],
    *,
    n: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric bootstrap CI for the mean. Returns (lower, upper)."""
    import random
    rng = random.Random(seed)
    k = len(values)
    if k == 0:
        return (0.0, 0.0)
    boot_means: list[float] = []
    for _ in range(n):
        s = sum(values[rng.randint(0, k - 1)] for _ in range(k)) / k
        boot_means.append(s)
    boot_means.sort()
    lo = boot_means[max(0, int(alpha / 2 * n))]
    hi = boot_means[min(n - 1, int((1 - alpha / 2) * n))]
    return (lo, hi)


def paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    *,
    n: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap CI for mean(a) - mean(b).

    Returns (mean_delta, lower, upper).
    """
    import random
    rng = random.Random(seed)
    k = len(a)
    if k == 0:
        return (0.0, 0.0, 0.0)
    deltas = [x - y for x, y in zip(a, b)]
    mean_delta = sum(deltas) / k
    boot_deltas: list[float] = []
    for _ in range(n):
        s = sum(deltas[rng.randint(0, k - 1)] for _ in range(k)) / k
        boot_deltas.append(s)
    boot_deltas.sort()
    lo = boot_deltas[max(0, int(alpha / 2 * n))]
    hi = boot_deltas[min(n - 1, int((1 - alpha / 2) * n))]
    return (mean_delta, lo, hi)
