"""SeekBench scorer (Phase 6.7).

SeekBench's paper defines three competencies:
  - grounded reasoning
  - evidence recovery
  - calibration alignment

We implement deterministic, dataset-schema-agnostic proxies so unit tests can
exercise the full pipeline without network / external dependencies.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional


_WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokens(s: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD_RE.finditer(s or "")}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def grounded_reasoning_score(*, reasoning: str, evidence: Iterable[str]) -> float:
    """Proxy groundedness: how much the reasoning overlaps with evidence tokens."""
    ev = " ".join([e for e in evidence if (e or "").strip()])
    return _jaccard(_tokens(reasoning), _tokens(ev))


def evidence_recovery_score(*, recovered_evidence: Iterable[str], gold_evidence: Iterable[str]) -> float:
    """Proxy recovery: token-level recall of gold evidence within recovered evidence."""
    gold_t = _tokens(" ".join(gold_evidence))
    rec_t = _tokens(" ".join(recovered_evidence))
    if not gold_t:
        # If there's no gold evidence, treat as neutral.
        return 0.5 if rec_t else 1.0
    if not rec_t:
        return 0.0
    return len(gold_t & rec_t) / len(gold_t)


def _parse_epistemic_tag(text: str) -> Optional[str]:
    """Extract KNOW/UNCERTAIN/UNKNOWN from a response if present."""
    t = (text or "").upper()
    for tag in ("UNKNOWN", "UNCERTAIN", "KNOW"):
        if tag in t:
            return tag
    return None


def calibration_alignment_score(*, response: str, has_supporting_evidence: bool) -> float:
    """Proxy alignment:
    - If evidence supports an answer, prefer KNOW.
    - If evidence doesn't, prefer UNKNOWN/UNCERTAIN (UNKNOWN best).
    """
    tag = _parse_epistemic_tag(response) or "UNCERTAIN"
    if has_supporting_evidence:
        return 1.0 if tag == "KNOW" else 0.4 if tag == "UNCERTAIN" else 0.0
    return 1.0 if tag == "UNKNOWN" else 0.7 if tag == "UNCERTAIN" else 0.0


@dataclass(frozen=True)
class SeekScores:
    grounded_reasoning: float
    evidence_recovery: float
    calibration_alignment: float

    @property
    def combined(self) -> float:
        # equal-weight average
        return (self.grounded_reasoning + self.evidence_recovery + self.calibration_alignment) / 3.0


def score_item(
    *,
    reasoning: str,
    response: str,
    recovered_evidence: Iterable[str],
    gold_evidence: Iterable[str],
) -> SeekScores:
    gold_e = [e for e in gold_evidence if (e or "").strip()]
    rec_e = [e for e in recovered_evidence if (e or "").strip()]
    gr = grounded_reasoning_score(reasoning=reasoning, evidence=rec_e or gold_e)
    er = evidence_recovery_score(recovered_evidence=rec_e, gold_evidence=gold_e)
    has_support = bool(gold_e) and (er >= 0.25)
    ca = calibration_alignment_score(response=response, has_supporting_evidence=has_support)
    return SeekScores(grounded_reasoning=gr, evidence_recovery=er, calibration_alignment=ca)


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def bootstrap_ci_mean(values: list[float], *, n: int = 2000, seed: int = 42) -> tuple[float, float]:
    """Small bootstrap for report display; deterministic."""
    if not values:
        return (0.0, 0.0)
    import random

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n):
        draw = [values[rng.randrange(0, len(values))] for _ in range(len(values))]
        samples.append(mean(draw))
    samples.sort()
    lo = samples[int(0.025 * (n - 1))]
    hi = samples[int(0.975 * (n - 1))]
    return (lo, hi)

