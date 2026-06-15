"""
Tests for amplitude-based QuantumBelief and unitary update.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like cognition / quantum-like Bayesian work on contextuality).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from brain.quantum.amplitude_belief.bridge import from_probabilities, to_probabilities
from brain.quantum.amplitude_belief.quantum_belief import QuantumBelief
from brain.quantum.amplitude_belief.unitary import unitary_update


def _l2(vec: np.ndarray) -> float:
    return float(np.sqrt(np.vdot(vec, vec).real))


def test_quantum_belief_state_vector_l2_normalized_at_construction():
    qb = QuantumBelief(
        state_vector=np.array([3.0 + 0.0j, 4.0 + 0.0j], dtype=np.complex128),
        basis_labels=["a", "b"],
    )
    assert math.isclose(_l2(qb.state_vector), 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_quantum_belief_rejects_mismatched_basis_labels_length():
    with pytest.raises(ValueError):
        QuantumBelief(
            state_vector=np.array([1.0 + 0.0j], dtype=np.complex128), basis_labels=["a", "b"]
        )


def test_born_rule_outputs_nonnegative_and_sums_to_one():
    qb = QuantumBelief(
        state_vector=np.array([1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128),
        basis_labels=["x", "y"],
    )
    probs = qb.measure()
    assert set(probs.keys()) == {"x", "y"}
    assert all(p >= 0.0 for p in probs.values())
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_from_probabilities_uses_sqrt_amplitudes_and_normalizes():
    qb = from_probabilities({"a": 2.0, "b": 2.0})
    # normalized to 0.5 each -> sqrt = ~0.7071
    assert math.isclose(abs(qb.state_vector[0]), math.sqrt(0.5), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(abs(qb.state_vector[1]), math.sqrt(0.5), rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(_l2(qb.state_vector), 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_to_probabilities_matches_born_rule():
    qb = from_probabilities({"a": 0.1, "b": 0.9})
    probs = to_probabilities(qb)
    assert math.isclose(probs["a"], 0.1, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(probs["b"], 0.9, rel_tol=0.0, abs_tol=1e-12)


def test_unitary_update_preserves_norm_for_various_strengths():
    qb0 = from_probabilities({"a": 0.2, "b": 0.8})
    for strength in [0.05, 0.2, 0.5, 1.0]:
        qb1 = unitary_update(qb0, "a", strength)
        assert math.isclose(_l2(qb1.state_vector), 1.0, rel_tol=0.0, abs_tol=1e-10)


def test_unitary_update_evidence_strength_zero_is_identity_ish():
    qb0 = from_probabilities({"a": 0.2, "b": 0.8})
    qb1 = unitary_update(qb0, "a", 0.0)
    assert qb1 is qb0


def test_unitary_update_moves_probability_toward_observation():
    qb0 = from_probabilities({"a": 0.1, "b": 0.9})
    p0 = qb0.measure()["a"]
    qb1 = unitary_update(qb0, "a", 0.4)
    p1 = qb1.measure()["a"]
    assert p1 > p0


def test_unitary_update_handles_novel_basis_expansion_and_normalization():
    qb0 = from_probabilities({"a": 0.5, "b": 0.5})
    qb1 = unitary_update(qb0, "c", 0.3)
    assert "c" in qb1.basis_labels
    assert qb1.n == 3
    assert math.isclose(_l2(qb1.state_vector), 1.0, rel_tol=0.0, abs_tol=1e-10)
    probs = qb1.measure()
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)


def test_round_trip_probs_to_amplitudes_to_probs_close():
    p0 = {"x": 0.25, "y": 0.5, "z": 0.25}
    qb = from_probabilities(p0)
    p1 = qb.measure()
    for k in p0:
        assert math.isclose(p0[k], p1[k], rel_tol=0.0, abs_tol=1e-12)


def test_from_probabilities_rejects_negative_or_empty():
    with pytest.raises(ValueError):
        from_probabilities({})
    with pytest.raises(ValueError):
        from_probabilities({"a": -0.1, "b": 1.1})


def test_from_probabilities_rejects_all_zero_mass():
    with pytest.raises(ValueError):
        from_probabilities({"a": 0.0, "b": 0.0})
