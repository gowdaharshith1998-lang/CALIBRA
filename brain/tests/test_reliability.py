"""
Phase 4c.1 — reliability tracking infrastructure tests.

Tests the n_confirmed / n_contradicted counters, reliability() method,
confirm() / contradict() methods, network wrappers, and BMR merge
behavior. Persistence round-trip too.
"""

import pytest
import pathlib

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
from brain.core.network import BeliefNetwork


# ============================================================
# Default values
# ============================================================


def test_belief_starts_with_zero_reliability_counters():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    assert b.n_confirmed == 0
    assert b.n_contradicted == 0


def test_categorical_starts_with_zero_reliability_counters():
    b = CategoricalBelief(name="x", alphas={})
    assert b.n_confirmed == 0
    assert b.n_contradicted == 0


def test_open_categorical_starts_with_zero_reliability_counters():
    b = OpenCategoricalBelief(name="x")
    assert b.n_confirmed == 0
    assert b.n_contradicted == 0


def test_default_reliability_is_one_half():
    """With no track record, reliability() = 1/2 = 0.5 (Laplace prior)."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    assert b.reliability() == pytest.approx(0.5)


# ============================================================
# confirm / contradict
# ============================================================


def test_confirm_increments_n_confirmed():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    b.confirm()
    assert b.n_confirmed == 1
    assert b.n_contradicted == 0


def test_contradict_increments_n_contradicted():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    b.contradict()
    assert b.n_confirmed == 0
    assert b.n_contradicted == 1


def test_reliability_formula_after_mixed_outcomes():
    """5 confirms, 2 contradicts -> (5+1)/(5+2+2) = 6/9 ~ 0.667"""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for _ in range(5):
        b.confirm()
    for _ in range(2):
        b.contradict()
    assert b.reliability() == pytest.approx(6/9)


def test_reliability_high_after_many_confirms():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for _ in range(100):
        b.confirm()
    # (100+1) / (100+0+2) ~ 0.99
    assert b.reliability() > 0.95


def test_reliability_low_after_many_contradicts():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for _ in range(100):
        b.contradict()
    # (0+1) / (0+100+2) ~ 0.01
    assert b.reliability() < 0.05


def test_categorical_confirm_contradict_work():
    b = CategoricalBelief(name="x", alphas={})
    b.confirm()
    b.confirm()
    b.contradict()
    assert b.n_confirmed == 2
    assert b.n_contradicted == 1
    assert b.reliability() == pytest.approx(3/5)


def test_open_categorical_confirm_contradict_work():
    b = OpenCategoricalBelief(name="x")
    b.confirm()
    b.contradict()
    assert b.n_confirmed == 1
    assert b.n_contradicted == 1
    assert b.reliability() == pytest.approx(2/4)


# ============================================================
# Network-level wrappers
# ============================================================


def test_network_confirm_increments_belief_counter():
    net = BeliefNetwork()
    net.add_belief(Belief(name="age", mu=30.0, kappa=1.0, nu=1.0, sigma_sq=1.0))
    net.confirm("age")
    assert net.beliefs["age"].n_confirmed == 1


def test_network_contradict_increments_belief_counter():
    net = BeliefNetwork()
    net.add_belief(Belief(name="age", mu=30.0, kappa=1.0, nu=1.0, sigma_sq=1.0))
    net.contradict("age")
    assert net.beliefs["age"].n_contradicted == 1


def test_network_confirm_unknown_belief_raises():
    net = BeliefNetwork()
    with pytest.raises(KeyError, match="not in network"):
        net.confirm("nonexistent")


def test_network_contradict_unknown_belief_raises():
    net = BeliefNetwork()
    with pytest.raises(KeyError, match="not in network"):
        net.contradict("nonexistent")


# ============================================================
# _apply_reliability_gate helper
# ============================================================


def test_reliability_gate_multiplies_confidence_by_reliability():
    from brain.core.calibration import _apply_reliability_gate
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    # Default reliability = 0.5
    effective = _apply_reliability_gate(b, raw_confidence=0.8)
    assert effective == pytest.approx(0.8 * 0.5)


def test_reliability_gate_high_reliability_preserves_confidence():
    from brain.core.calibration import _apply_reliability_gate
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for _ in range(100):
        b.confirm()
    # reliability ~ 0.99
    effective = _apply_reliability_gate(b, raw_confidence=0.8)
    assert effective > 0.75  # close to 0.8


def test_reliability_gate_low_reliability_drops_confidence():
    from brain.core.calibration import _apply_reliability_gate
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for _ in range(20):
        b.contradict()
    # reliability ~ 0.045
    effective = _apply_reliability_gate(b, raw_confidence=0.9)
    assert effective < 0.1  # high confidence collapses


# ============================================================
# Persistence v4 round-trip
# ============================================================


def test_persistence_round_trips_reliability_counters(tmp_path):
    from brain.memory.persistence import save, load

    net = BeliefNetwork()
    b = Belief(name="age", mu=30.0, kappa=1.0, nu=1.0, sigma_sq=1.0)
    for _ in range(7):
        b.confirm()
    for _ in range(3):
        b.contradict()
    net.add_belief(b)

    path = tmp_path / "net.json"
    save(net, path)
    loaded = load(path)

    assert loaded.beliefs["age"].n_confirmed == 7
    assert loaded.beliefs["age"].n_contradicted == 3
    assert loaded.beliefs["age"].reliability() == pytest.approx(8/12)


def test_persistence_old_format_loads_with_zero_counters(tmp_path):
    """Pre-v4 files without reliability fields should load with
    n_confirmed=0 and n_contradicted=0 — backward compat.

    The actual save format uses a LIST of belief dicts (each with its own
    'name' field) and a LIST of edge dicts.
    """
    import json
    fake_v3 = {
        "version": 3,
        "saved_at": 0.0,
        "n_propagations": 0,
        "beliefs": [
            {
                "type": "Belief",
                "name": "old_belief",
                "mu": 5.0,
                "tau": 1.0,
                "last_update": 0.0,
                "n_updates": 5,
                "prior_mu": 5.0,
                "prior_tau": 1.0,
                "log_likelihood_sum": 0.0,
                "kappa": 6.0,
                "nu": 6.0,
                "sigma_sq": 1.0,
                "evidence_log": [4.0, 5.0, 5.0, 6.0, 5.0],
                # NO n_confirmed, NO n_contradicted - pre-v4 format
            }
        ],
        "edges": [],
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(fake_v3))

    from brain.memory.persistence import load
    net = load(path)
    b = net.beliefs["old_belief"]
    assert b.n_confirmed == 0
    assert b.n_contradicted == 0
    assert b.reliability() == pytest.approx(0.5)


def test_persistence_format_version_is_four():
    from brain.memory.persistence import FORMAT_VERSION
    assert FORMAT_VERSION == 4


# ============================================================
# BMR merges sum reliability counters
# ============================================================


def test_bmr_nig_merge_sums_reliability_counters():
    from brain.core.bmr import _merge_nig

    a = Belief(name="a", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0,
               n_confirmed=3, n_contradicted=1)
    b = Belief(name="b", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0,
               n_confirmed=2, n_contradicted=4)
    merged = _merge_nig(a, b, merged_name="m")
    assert merged.n_confirmed == 5
    assert merged.n_contradicted == 5


def test_bmr_categorical_merge_sums_reliability_counters():
    from brain.core.bmr import _merge_categorical

    a = CategoricalBelief(name="a", alphas={"x": 1.0},
                          n_confirmed=10, n_contradicted=2)
    b = CategoricalBelief(name="b", alphas={"x": 1.0},
                          n_confirmed=5, n_contradicted=3)
    merged = _merge_categorical(a, b, merged_name="m")
    assert merged.n_confirmed == 15
    assert merged.n_contradicted == 5


def test_bmr_open_categorical_merge_sums_reliability_counters():
    from brain.core.bmr import _merge_open_categorical

    a = OpenCategoricalBelief(name="a", n_confirmed=4, n_contradicted=0)
    b = OpenCategoricalBelief(name="b", n_confirmed=1, n_contradicted=2)
    merged = _merge_open_categorical(a, b, merged_name="m")
    assert merged.n_confirmed == 5
    assert merged.n_contradicted == 2
