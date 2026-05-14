"""Evidence sampler for expected information gain computation."""

from __future__ import annotations

import hashlib
import random

from collections.abc import Iterable

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief


def _seed_from(question: str, belief_name: str, kind: str, n: int) -> int:
    key = f"{question}::{belief_name}::{kind}::{n}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def sample_answers(question: str, belief, n: int = 32) -> list:
    """
    Draw a candidate answer set conditioned on belief state.

    The sampler deliberately keeps output shape aligned with existing belief
    implementations:
      - categorical beliefs yield string labels
      - Gaussian beliefs yield floats
      - fallback uses deterministic pseudo-random floats from question hash
    """
    n = max(1, int(n))
    name = getattr(belief, "name", "belief")

    if isinstance(belief, (CategoricalBelief, OpenCategoricalBelief)):
        probs = dict(getattr(belief, "probabilities")())
        if not probs:
            return []
        labels = list(probs)
        weights = [float(probs[k]) for k in labels]
        total = sum(max(1e-12, w) for w in weights)
        cum = []
        running = 0.0
        for w in weights:
            running += max(1e-12, w) / total
            cum.append(running)
        rng = random.Random(_seed_from(question, name, "cat", n))
        out: list[str] = []
        for _ in range(n):
            r = rng.random()
            for label, edge in zip(labels, cum):
                if r <= edge:
                    out.append(label)
                    break
        return out

    if isinstance(belief, Belief):
        mu, sigma = belief.predict()
        sigma = float(abs(sigma))
        if not (sigma > 0 and belief.tau > 0):
            sigma = 1.0
        seed = _seed_from(question, name, "gauss", n)
        rng = random.Random(seed)
        return [float(rng.gauss(float(mu), float(sigma))) for _ in range(n)]

    # Generic numeric fallback
    rng = random.Random(_seed_from(question, name, "generic", n))
    return [float(rng.uniform(-1.0, 1.0)) for _ in range(n)]
