"""State evolution operators for quantum-memory."""

from __future__ import annotations

import numpy as np

from .state import MemoryState


def evolve_phase(state: MemoryState, hamiltonian: np.ndarray, dt: float) -> MemoryState:
    """Apply Schrödinger evolution.

    ``|ψ(t+dt)⟩ = exp(-i H dt) |ψ(t)⟩``
    """
    h = np.asarray(hamiltonian, dtype=np.complex128)
    if h.shape != (state.amplitudes.size, state.amplitudes.size):
        raise ValueError("Hamiltonian shape does not match state dimension")

    U = _expm_ik(h, float(dt))
    if not np.allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=1e-8, rtol=1e-8):
        raise RuntimeError("evolution operator is not unitary")

    new_amplitudes = U @ state.amplitudes
    return MemoryState(new_amplitudes, state.basis_labels)


def _expm_ik(hamiltonian: np.ndarray, dt: float) -> np.ndarray:
    """Compute ``exp(-iHdt)`` with scipy fallback to eigendecomposition."""
    try:
        from scipy.linalg import expm  # type: ignore[import-not-found]

        return expm(-1j * hamiltonian * dt)
    except Exception:
        eigvals, eigvecs = np.linalg.eig(hamiltonian)
        inv = np.linalg.inv(eigvecs)
        return eigvecs @ np.diag(np.exp(-1j * eigvals * dt)) @ inv


__all__ = ["evolve_phase"]

