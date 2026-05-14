r"""
Unitary update operators for amplitude-based beliefs.

We implement a minimal unitary update: a 2D rotation in the subspace spanned by
the current maximum-probability basis state and an observed basis state,
embedded into an \(N \\times N\\) identity.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like cognition / quantum-like Bayesian work on contextuality).
"""

from __future__ import annotations

import math

import numpy as np

from .quantum_belief import QuantumBelief, _l2_norm


def _rotation_2d(theta: float) -> tuple[float, float]:
    c = math.cos(theta)
    s = math.sin(theta)
    return c, s


def is_unitary(matrix: np.ndarray, *, tol: float = 1e-9) -> bool:
    """
    Check whether a matrix is approximately unitary.
    """
    A = np.asarray(matrix)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return False
    d = A.shape[0]
    eye = np.eye(d, dtype=np.complex128)
    prod = A.conj().T @ A
    return np.allclose(prod, eye, atol=tol, rtol=tol)


def unitary_update(
    belief: QuantumBelief,
    observation_label: str,
    evidence_strength: float,
    *,
    tol: float = 1e-9,
) -> QuantumBelief:
    """
    Update a `QuantumBelief` via a unitary rotation towards `observation_label`.

    - If `observation_label` is new, the basis is expanded (zero amplitude) and
      then rotated into.
    - `evidence_strength` in [0, 1] controls the rotation angle
      theta = evidence_strength * (pi/2).
    - Norm preservation is verified within `tol`.
    """

    if not isinstance(observation_label, str) or observation_label == "":
        raise ValueError("observation_label must be a non-empty string")
    if not isinstance(evidence_strength, (int, float)) or not math.isfinite(evidence_strength):
        raise ValueError("evidence_strength must be a finite real number")
    if evidence_strength < 0.0 or evidence_strength > 1.0:
        raise ValueError("evidence_strength must be in [0, 1]")
    if tol <= 0.0:
        raise ValueError("tol must be > 0")

    if evidence_strength == 0.0:
        return belief

    if observation_label not in belief.basis_labels:
        belief = belief.with_expanded_basis([observation_label])

    j = belief.basis_labels.index(observation_label)
    i = belief.basis_labels.index(belief.argmax_label())

    if i == j:
        return belief

    theta = float(evidence_strength) * (math.pi / 2.0)
    c, s = _rotation_2d(theta)

    n = belief.n
    U = np.eye(n, dtype=np.complex128)
    # Real rotation is unitary (orthogonal) and works for complex vectors.
    U[i, i] = c
    U[i, j] = -s
    U[j, i] = s
    U[j, j] = c

    before = belief.state_vector
    norm_before = _l2_norm(before)
    after = U @ before
    norm_after = _l2_norm(after)

    if abs(norm_before - 1.0) > 10.0 * tol:
        raise ValueError("belief state_vector is not normalized")
    if abs(norm_after - norm_before) > tol:
        raise ValueError("unitary update failed to preserve L2 norm within tolerance")

    return QuantumBelief(state_vector=after, basis_labels=belief.basis_labels)
