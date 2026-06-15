"""Real-math tests for ``brain.quantum_memory``."""

from __future__ import annotations

import numpy as np
import pytest

from brain.quantum_memory.amplitude import compute_amplitude
from brain.quantum_memory.collapse import collapse
from brain.quantum_memory.interference import interfere
from brain.quantum_memory.phase import evolve_phase
from brain.quantum_memory.state import MemoryState
from brain.quantum_memory.traversal import build_ring_adjacency, quantum_walk


def test_born_rule_equal_superposition():
    state = MemoryState(
        np.array([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)], dtype=np.complex128),
        basis_labels=["0", "1"],
    )
    assert state.probabilities.tolist() == pytest.approx([0.5, 0.5], abs=1e-10)


def test_unitary_evolution_preserves_norm():
    state = MemoryState(
        np.array([1.0 / np.sqrt(2), 1.0j / np.sqrt(2)], dtype=np.complex128),
        basis_labels=["0", "1"],
    )
    hamiltonian = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    evolved = evolve_phase(state, hamiltonian, dt=0.37)
    assert float(np.linalg.norm(evolved.amplitudes) ** 2) == pytest.approx(1.0, abs=1e-10)


def test_double_slit_interference_terms():
    a_mag = 0.25
    amp_a = a_mag + 0.0j
    amp_b = a_mag + 0.0j
    same = interfere(amp_a, amp_b)
    pi = np.exp(1j * np.pi)
    opposite = interfere(amp_a, amp_b * pi)

    assert same["classical_sum"] == pytest.approx(2 * a_mag**2, rel=1e-12)
    assert same["quantum_sum"] == pytest.approx(4 * a_mag**2, rel=1e-12)
    assert same["interference_term"] == pytest.approx(2 * a_mag**2, rel=1e-12)

    assert opposite["quantum_sum"] == pytest.approx(0.0, abs=1e-12)
    assert opposite["classical_sum"] == pytest.approx(2 * a_mag**2, rel=1e-12)
    assert opposite["interference_term"] == pytest.approx(-2 * a_mag**2, rel=1e-12)


def test_repeated_measurement_matches_born_statistics():
    state = MemoryState(
        np.array([np.sqrt(0.7), np.sqrt(0.3)], dtype=np.complex128), basis_labels=["0", "1"]
    )
    observable = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    outcomes: list[int] = []
    for _ in range(1000):
        value, _ = collapse(state, observable)
        outcomes.append(1 if value > 0 else -1)

    freq_plus = sum(1 for value in outcomes if value > 0) / len(outcomes)
    freq_minus = 1.0 - freq_plus
    p_plus = 0.7

    sigma_plus = np.sqrt(p_plus * (1 - p_plus) / len(outcomes))
    sigma_minus = np.sqrt((1 - p_plus) * p_plus / len(outcomes))

    assert freq_plus == pytest.approx(p_plus, abs=3 * sigma_plus)
    assert freq_minus == pytest.approx(1 - p_plus, abs=3 * sigma_minus)


def test_quantum_walk_outperforms_classical_hitting_time_on_4_cycle():
    adjacency = build_ring_adjacency(4)
    n = adjacency.shape[0]
    uniform = np.ones(n, dtype=float) / n

    # Classical comparison chain with a high self-loop penalty (slow mix).
    stay = 0.9
    transition = np.zeros_like(adjacency, dtype=float)
    for idx in range(n):
        transition[idx, idx] += stay
        neighbors = np.flatnonzero(adjacency[idx] > 0.0)
        for node in neighbors:
            transition[idx, node] += (1 - stay) / len(neighbors)

    def total_variation(dist: np.ndarray) -> float:
        return 0.5 * float(np.sum(np.abs(dist - uniform)))

    classical_dists: list[np.ndarray] = []
    classical = np.zeros(n, dtype=float)
    classical[0] = 1.0
    for _ in range(80):
        classical_dists.append(classical.copy())
        classical = classical @ transition

    quantum_dists = [np.abs(quantum_walk(adjacency, t, start_index=0)) ** 2 for t in range(80)]
    eps = 0.2

    def first_hit(dists: list[np.ndarray], threshold: float) -> int:
        for step, dist in enumerate(dists):
            if total_variation(dist) <= threshold:
                return step
        return len(dists)

    classical_hitting = first_hit(classical_dists, eps)
    quantum_hitting = first_hit(quantum_dists, eps)

    assert quantum_hitting <= classical_hitting
    assert quantum_hitting > 0
