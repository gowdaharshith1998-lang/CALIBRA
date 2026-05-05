r"""
Quantum-classical bridge functions for amplitude beliefs.

We provide minimal conversions between classical categorical probabilities and
quantum-like amplitude states:
- probabilities -> amplitudes: \(a_k = \\sqrt{p_k}\\) (real, non-negative)
- amplitudes -> probabilities: Born rule \(p_k = |a_k|^2\\)

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like cognition / quantum-like Bayesian work on contextuality).
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

from .quantum_belief import QuantumBelief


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

