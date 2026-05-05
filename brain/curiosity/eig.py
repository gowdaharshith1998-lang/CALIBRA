"""Expected information gain heuristic for categorical beliefs (Phase 5.15)."""

from __future__ import annotations

import math

from brain.core.belief import Belief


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
