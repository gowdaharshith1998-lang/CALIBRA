"""
QuantumBelief: complex amplitude belief state + Born-rule measurement.

This is a "quantum-like" (classical simulation) representation where a belief
is a complex state vector over labeled basis outcomes. Measurement maps the
state to classical probabilities via the Born rule.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like cognition / quantum-like Bayesian work on contextuality).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


def _as_complex_vector(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError("state_vector must be 1D shape (N,)")
    if arr.size == 0:
        raise ValueError("state_vector must be non-empty")
    if arr.dtype != np.complex128:
        arr = arr.astype(np.complex128, copy=False)
    return arr


def _l2_norm(vec: np.ndarray) -> float:
    # np.vdot conjugates the first argument (standard complex inner product).
    return float(np.sqrt(np.vdot(vec, vec).real))


def _normalize(vec: np.ndarray) -> np.ndarray:
    n = _l2_norm(vec)
    if not math.isfinite(n) or n <= 0.0:
        raise ValueError("state_vector must have finite, non-zero L2 norm")
    return vec / n


@dataclass(frozen=True, slots=True)
class QuantumBelief:
    """
    Immutable complex amplitude state vector with labeled basis outcomes.

    Invariants:
    - `state_vector` is complex128, shape (N,)
    - `basis_labels` length equals N
    - `state_vector` is L2-normalized (within tolerance; renormalized on build)
    """

    state_vector: np.ndarray
    basis_labels: list[str]

    def __post_init__(self) -> None:
        vec = _as_complex_vector(self.state_vector)

        labels = list(self.basis_labels)
        if len(labels) != vec.size:
            raise ValueError("basis_labels length must match state_vector length")
        if any((not isinstance(lbl, str) or lbl == "") for lbl in labels):
            raise ValueError("basis_labels must be non-empty strings")
        if len(set(labels)) != len(labels):
            raise ValueError("basis_labels must be unique")

        vec_n = _normalize(vec)
        object.__setattr__(self, "state_vector", vec_n)
        object.__setattr__(self, "basis_labels", labels)

    @property
    def n(self) -> int:
        return int(self.state_vector.size)

    def measure(self) -> dict[str, float]:
        """
        Born-rule measurement.

        Returns a mapping label -> probability, with probabilities normalized to
        sum to 1 (numerical stability).
        """

        probs = np.abs(self.state_vector) ** 2
        total = float(probs.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("invalid probability mass from state_vector")
        probs = probs / total
        probs = np.clip(probs, 0.0, 1.0)
        # Re-normalize after clipping for tiny negative drift.
        probs = probs / float(probs.sum())
        return {lbl: float(p) for lbl, p in zip(self.basis_labels, probs)}

    def argmax_label(self) -> str:
        probs = np.abs(self.state_vector) ** 2
        return self.basis_labels[int(np.argmax(probs))]

    def with_expanded_basis(self, new_labels: Iterable[str]) -> "QuantumBelief":
        """
        Return a new belief with appended zero-amplitude basis labels.

        This preserves L2 norm and allows later unitary updates to move amplitude
        into the newly introduced subspace.
        """

        extra = list(new_labels)
        if not extra:
            return self
        if any((not isinstance(lbl, str) or lbl == "") for lbl in extra):
            raise ValueError("new basis labels must be non-empty strings")
        if any(lbl in set(self.basis_labels) for lbl in extra):
            raise ValueError("new basis labels must be novel")
        if len(set(extra)) != len(extra):
            raise ValueError("new basis labels must be unique")

        vec = np.concatenate([self.state_vector, np.zeros(len(extra), dtype=np.complex128)])
        labels = [*self.basis_labels, *extra]
        return QuantumBelief(state_vector=vec, basis_labels=labels)

