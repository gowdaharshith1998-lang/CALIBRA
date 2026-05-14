"""Quantum state representation used by quantum-memory modules."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MemoryState:
    """Amplitude-level state over a discrete basis.

    Parameters
    ----------
    amplitudes:
        Complex amplitudes in the computational basis.
    basis_labels:
        Labels for basis indices.
    """

    amplitudes: np.ndarray
    basis_labels: list[str]

    def __post_init__(self) -> None:
        amplitudes = np.asarray(self.amplitudes, dtype=np.complex128)
        if amplitudes.ndim != 1:
            raise ValueError("MemoryState amplitudes must be a 1D array")
        if amplitudes.size == 0:
            raise ValueError("MemoryState amplitudes cannot be empty")
        if amplitudes.size != len(self.basis_labels):
            raise ValueError("Basis labels count must match amplitudes length")

        norm = np.linalg.norm(amplitudes)
        if not np.isfinite(norm) or norm <= 0.0:
            raise ValueError("MemoryState amplitudes must have non-zero finite norm")

        normalized = amplitudes / norm
        object.__setattr__(self, "amplitudes", normalized.astype(np.complex128))

    @property
    def probabilities(self) -> np.ndarray:
        """Return Born-rule probabilities for each basis state."""

        return np.abs(self.amplitudes) ** 2

    def inner_product(self, other: "MemoryState") -> complex:
        """Return the Hilbert-space overlap ``⟨self|other⟩``."""
        if not isinstance(other, MemoryState):
            raise TypeError(f"expected MemoryState, got {type(other).__name__}")
        if other.basis_labels != self.basis_labels:
            raise ValueError("MemoryState basis labels must match for inner product")
        return np.vdot(self.amplitudes, other.amplitudes)


# Compatibility shim: callers in older tests used ``NodeState``.
NodeState = MemoryState

__all__ = ["MemoryState", "NodeState"]

