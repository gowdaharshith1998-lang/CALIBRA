"""Expected information gain routines for curiosity scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass
from copy import deepcopy

from brain.core.belief import Belief
from brain.curiosity.answer_sampler import sample_answers


@dataclass(frozen=True)
class EIGResult:
    """Structured expected-information-gain result."""
    value: float
    prior_entropy: float
    expected_posterior_entropy: float
    n_samples: int


def categorical_entropy_probs(probs: dict[str, float]) -> float:
    h = 0.0
    for p in probs.values():
        if p <= 0.0:
            continue
        h -= float(p) * math.log(float(p) + 1e-15)
    return h


def eig_clarify_categorical(alphas: dict[str, float]) -> tuple[float, str]:
    """Upper-bound style EIG: entropy drop if we hypothetically sharpen the top‑2 gap."""
    if not alphas:
        return 0.0, ""
    total = sum(max(1e-9, float(a)) for a in alphas.values())
    probs = {k: max(1e-9, float(v)) / total for k, v in alphas.items()}
    h0 = categorical_entropy_probs(probs)
    if len(probs) < 2:
        return max(0.0, h0), max(probs, key=lambda k: probs[k])
    ranked = sorted(probs.items(), key=lambda kv: -kv[1])
    focal = ranked[0][0]
    # Hypothetical: answer removes ambiguity between top two masses.
    p1, p2 = ranked[0][1], ranked[1][1]
    shrunk = dict(probs)
    merged = min(1.0, p1 + p2)
    shrunk[focal] = merged
    shrunk[ranked[1][0]] = 1e-9
    t2 = sum(max(1e-9, v) for v in shrunk.values())
    shrunk = {k: v / t2 for k, v in shrunk.items()}
    h1 = categorical_entropy_probs(shrunk)
    return max(0.0, h0 - h1), focal


def eig_for_uncertain_any(belief: object) -> tuple[float, str]:
    alphas = getattr(belief, "alphas", None)
    if alphas:
        return eig_clarify_categorical(dict(alphas))
    if isinstance(belief, Belief):
        tau = max(float(belief.tau), 1e-15)
        h = max(0.0, math.log(math.sqrt((1.0 / tau) / (2 * math.pi * math.e)) + 1.0))
        return h, belief.name
    return 0.05, ""


def _belief_entropy(belief: object) -> float:
    """Return Shannon / Gaussian posterior entropy for supported belief types."""
    if hasattr(belief, "entropy"):
        value = getattr(belief, "entropy")()
        try:
            fval = float(value)
            if math.isfinite(fval):
                return max(0.0, fval)
        except Exception:
            pass

    if isinstance(belief, Belief):
        tau = max(1e-15, float(getattr(belief, "tau", 1e-15)))
        # Gaussian differential entropy (in nats), matching earlier
        # conventions used in this repository.
        return 0.5 * math.log((2.0 * math.pi * math.e) / tau)

    return 0.0


def _safe_update(belief: object, answer) -> object | None:
    """
    Apply an evidence-conditioned update to a copy of ``belief``.

    Supports Belief/Belief-like Gaussian and both categorical variants.
    Returns ``None`` if an answer could not be applied.
    """
    b = deepcopy(belief)
    try:
        if isinstance(answer, str):
            if hasattr(b, "update"):
                try:
                    b.update(answer, evidence_weight=1.0)
                    return b
                except TypeError:
                    b.update(answer, 1.0)
                    return b
        else:
            if hasattr(b, "update"):
                try:
                    b.update(float(answer), evidence_precision=1.0)
                except TypeError:
                    b.update(float(answer), 1.0)
                return b
    except Exception:
        return None
    return None


def compute(
    question: str,
    belief: object,
    *,
    n_samples: int = 32,
) -> EIGResult:
    """Expected information gain under sampling:

    EIG = H(prior) - E_a[H(belief | q, a)]
    """
    n = max(1, int(n_samples))
    prior_entropy = _belief_entropy(belief)
    answers = sample_answers(question, belief, n=n)
    if not answers:
        return EIGResult(
            value=0.0,
            prior_entropy=prior_entropy,
            expected_posterior_entropy=prior_entropy,
            n_samples=n,
        )

    posterior_entropies: list[float] = []
    for answer in answers:
        updated = _safe_update(belief, answer)
        if updated is None:
            continue
        posterior_entropies.append(_belief_entropy(updated))

    if not posterior_entropies:
        # Conservative fallback: no updates succeeded; return non-informative.
        return EIGResult(
            value=0.0,
            prior_entropy=prior_entropy,
            expected_posterior_entropy=prior_entropy,
            n_samples=n,
        )

    expected_post = sum(posterior_entropies) / len(posterior_entropies)
    eig = max(0.0, prior_entropy - expected_post)
    return EIGResult(
        value=eig,
        prior_entropy=prior_entropy,
        expected_posterior_entropy=expected_post,
        n_samples=len(posterior_entropies),
    )
