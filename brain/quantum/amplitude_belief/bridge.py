"""
Quantum-classical bridge functions for amplitude beliefs.

Minimal conversion helpers between classical probability objects and
complex-amplitude quantum states.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from brain.core.belief import EPSILON, Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief

from .quantum_belief import QuantumBelief, QuantumObservable


def from_probabilities(probabilities: Mapping[str, float]) -> QuantumBelief:
    """
    Build a `QuantumBelief` from a categorical distribution.

    Amplitudes are set to sqrt(probability) with zero phase. Input is normalized
    if it doesn't already sum to 1.
    """
    if not isinstance(probabilities, Mapping):
        raise TypeError("probabilities must be a mapping label->float")
    if not probabilities:
        raise ValueError("probabilities must be non-empty")

    labels = list(probabilities.keys())
    ps = np.array([float(probabilities[lbl]) for lbl in labels], dtype=np.float64)
    if np.any(~np.isfinite(ps)):
        raise ValueError("probabilities must be finite")
    if np.any(ps < 0.0):
        raise ValueError("probabilities must be non-negative")
    total = float(ps.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("probabilities must have positive total mass")
    ps = ps / total

    amps = np.sqrt(ps).astype(np.complex128)
    return QuantumBelief(state_vector=amps, basis_labels=labels)


def to_probabilities(belief: QuantumBelief) -> dict[str, float]:
    return belief.measure()


def from_categorical(probabilities: Mapping[str, float]) -> QuantumBelief:
    return from_probabilities(probabilities)


def to_categorical(belief: QuantumBelief) -> dict[str, float]:
    return to_probabilities(belief)


def _gaussian_to_probs(belief: Belief) -> dict[str, float]:
    mu = float(getattr(belief, "mu", 0.0))
    tau = float(getattr(belief, "tau", EPSILON))
    scale = 1.0 + max(EPSILON, tau)
    left = 0.5 - 0.5 * math.tanh(mu / scale)
    right = 1.0 - left
    return {"low": max(EPSILON, left), "high": max(EPSILON, right)}


def _belief_to_probs(belief) -> dict[str, float]:
    if isinstance(belief, Belief):
        return _gaussian_to_probs(belief)
    if isinstance(belief, CategoricalBelief):
        probs = belief.probabilities()
        return {str(k): float(v) for k, v in probs.items()} if probs else {"empty": 1.0}
    if isinstance(belief, OpenCategoricalBelief):
        probs = belief.probabilities()
        return {str(k): float(v) for k, v in probs.items()} if probs else {"empty": 1.0}
    if isinstance(belief, Mapping):
        if not belief:
            return {"empty": 1.0}
        return {str(k): float(v) for k, v in belief.items()}
    raise TypeError(f"unsupported belief type in bridge: {type(belief)!r}")


def classical_to_quantum(evidence) -> QuantumBelief:
    """
    Convert a classical belief object / numeric / string into a QuantumBelief.
    """
    if isinstance(evidence, QuantumBelief):
        return evidence

    if isinstance(evidence, (Belief, CategoricalBelief, OpenCategoricalBelief, Mapping)):
        probs = _belief_to_probs(evidence)
        return from_probabilities(probs)

    if isinstance(evidence, (int, float)):
        mu = float(evidence)
        p_high = 1.0 / (1.0 + math.exp(-mu))
        return from_probabilities({"neg": max(EPSILON, 1.0 - p_high), "pos": max(EPSILON, p_high)})

    if isinstance(evidence, str):
        digest = hashlib.sha256(evidence.encode("utf-8", errors="ignore")).digest()
        p_pos = (digest[0] / 255.0) if len(digest) > 0 else 0.5
        p_pos = 0.25 + 0.5 * p_pos
        return from_probabilities({"a": max(EPSILON, 1.0 - p_pos), "b": max(EPSILON, p_pos)})

    # Conservative fallback
    return from_probabilities({"other": 0.5, "fallback": 0.5})


def quantum_to_classical(quantum_state: QuantumBelief) -> QuantumToClassicalResult:
    probs = quantum_state.measure()
    confidence = float(max(probs.values(), default=0.0))
    if confidence < 0.0:
        confidence = 0.0
    if confidence > 1.0:
        confidence = 1.0
    state = "UNKNOWN"
    if confidence >= 0.8:
        state = "KNOW"
    elif confidence >= 0.4:
        state = "UNCERTAIN"
    return QuantumToClassicalResult(
        probabilities=probs,
        confidence=confidence,
        state=state,
    )


def belief_to_observable(belief) -> QuantumObservable:
    probs = _belief_to_probs(belief)
    labels = tuple(probs.keys())
    return QuantumObservable.from_basis_labels(labels=tuple(labels))


@dataclass(frozen=True, slots=True)
class QuantumToClassicalResult:
    probabilities: dict[str, float]
    confidence: float
    state: str = ""


__all__ = [
    "from_probabilities",
    "to_probabilities",
    "from_categorical",
    "to_categorical",
    "classical_to_quantum",
    "quantum_to_classical",
    "belief_to_observable",
    "QuantumToClassicalResult",
]
