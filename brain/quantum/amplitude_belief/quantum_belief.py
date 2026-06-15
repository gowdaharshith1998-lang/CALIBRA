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

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

EPSILON = 1e-12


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


def _default_projector(dim: int, idx: int) -> np.ndarray:
    proj = np.zeros((dim, dim), dtype=np.complex128)
    proj[idx, idx] = 1.0 + 0.0j
    return proj


@dataclass(frozen=True, slots=True)
class QuantumObservable:
    """
    Projector-valued measurement in a finite basis.

    projectors maps symbolic outcomes -> projectors. Diagonal projectors are
    enough for the current use case (e.g., basis-state eigen-measurements).
    """

    projectors: Mapping[object, np.ndarray]

    @classmethod
    def from_basis_labels(cls, labels: Sequence[str]) -> QuantumObservable:
        basis = tuple(str(x) for x in labels)
        if not basis:
            raise ValueError("labels must be non-empty")
        return cls(
            projectors={name: _default_projector(len(basis), i) for i, name in enumerate(basis)}
        )


@dataclass(frozen=True, slots=True)
class QuantumMeasurement:
    """Projective measurement result with a chainable ``then_measure``."""

    outcome: object
    state: QuantumBelief

    def then_measure(self, observable: QuantumObservable) -> tuple[object, QuantumBelief]:
        return self.state.measure(observable)

    def __iter__(self):
        return iter((self.outcome, self.state))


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

    def _measure_distribution(self) -> dict[str, float]:
        probs = np.abs(self.state_vector) ** 2
        total = float(probs.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("invalid probability mass from state_vector")
        probs = probs / total
        probs = np.clip(probs, 0.0, 1.0)
        probs = probs / float(probs.sum())
        return {lbl: float(p) for lbl, p in zip(self.basis_labels, probs, strict=False)}

    def measure(self, observable: QuantumObservable | None = None):
        """
        Born-rule measurement.

        - Without `observable`: return dict[label -> P(label)].
        - With `observable`: return `QuantumMeasurement`, whose `then_measure`
          method enables chained projective measurements.
        """
        if observable is None:
            return self._measure_distribution()
        return self._measure_with_observable(observable)

    def _measure_with_observable(self, observable: QuantumObservable) -> QuantumMeasurement:
        if not isinstance(observable, QuantumObservable):
            raise TypeError("observable must be QuantumObservable")

        n = self.n
        if n == 0:
            raise ValueError("cannot measure empty state")

        vec = self.state_vector
        best_prob = -1.0
        best_outcome = None
        best_state = None

        for outcome, projector in observable.projectors.items():
            if not isinstance(projector, np.ndarray) or projector.shape != (n, n):
                raise ValueError("projector must match belief dimension")
            projected = projector @ vec
            p = float(np.vdot(projected, projected).real)
            if p < EPSILON:
                continue
            if p > best_prob:
                normalized = projected / math.sqrt(p)
                best_prob = p
                best_outcome = outcome
                best_state = QuantumBelief(
                    state_vector=normalized,
                    basis_labels=self.basis_labels,
                )

        if best_state is None or best_outcome is None:
            raise ValueError("projective measurement had zero probability on all outcomes")

        return QuantumMeasurement(outcome=best_outcome, state=best_state)

    def inner_product(self, other: QuantumBelief) -> complex:
        if not isinstance(other, QuantumBelief):
            raise TypeError(f"other must be QuantumBelief, got {type(other)!r}")
        if self.n != other.n:
            raise ValueError("state dimensions must match")
        return np.vdot(self.state_vector, other.state_vector)

    def argmax_label(self) -> str:
        probs = np.abs(self.state_vector) ** 2
        return self.basis_labels[int(np.argmax(probs))]

    def with_expanded_basis(self, new_labels: Iterable[str]) -> QuantumBelief:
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
