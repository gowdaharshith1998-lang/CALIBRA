"""
Tests for Phase 4b.0 — evidence_log on Belief, CategoricalBelief, OpenCategoricalBelief.

Verifies:
  - New beliefs start with empty evidence_log
  - update() appends the raw observation
  - log entries match the call order
  - Persistence round-trip preserves the log
"""

from __future__ import annotations

import pytest

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief

# ============================================================
# NIG-Gaussian Belief
# ============================================================


def test_belief_starts_with_empty_evidence_log():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    assert b.evidence_log == []


def test_belief_update_appends_observation():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    b.update(evidence_value=3.14)
    assert b.evidence_log == [3.14]


def test_belief_multiple_updates_preserve_order():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    obs = [1.0, 2.5, -1.7, 100.0]
    for x in obs:
        b.update(evidence_value=x)
    assert b.evidence_log == obs


def test_belief_evidence_log_length_matches_n_updates():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for x in range(20):
        b.update(evidence_value=float(x))
    assert len(b.evidence_log) == b.n_updates == 20


def test_plain_gaussian_belief_also_logs_evidence():
    """Plain (non-NIG) Belief should also accumulate evidence_log."""
    b = Belief(name="x", mu=0.0, tau=1.0)  # plain, no NIG params
    b.update(evidence_value=5.0)
    assert b.evidence_log == [5.0]


# ============================================================
# CategoricalBelief
# ============================================================


def test_categorical_starts_with_empty_evidence_log():
    b = CategoricalBelief(name="x", alphas={})
    assert b.evidence_log == []


def test_categorical_update_appends_category():
    b = CategoricalBelief(name="x", alphas={})
    b.update(category="dentist")
    assert b.evidence_log == ["dentist"]


def test_categorical_multiple_updates_preserve_order():
    b = CategoricalBelief(name="x", alphas={})
    cats = ["a", "b", "a", "c", "b", "b"]
    for c in cats:
        b.update(category=c)
    assert b.evidence_log == cats


# ============================================================
# OpenCategoricalBelief
# ============================================================


def test_open_categorical_starts_with_empty_evidence_log():
    b = OpenCategoricalBelief(name="x")
    assert b.evidence_log == []


def test_open_categorical_logs_raw_observation_not_canonical():
    """If 'software developer' clusters into existing 'software engineer'
    canonical, the evidence_log should still record 'software developer'
    (the raw observation), not 'software engineer' (the canonical).
    This matters for joint_log_likelihood: we need raw obs to re-score
    under post-merge canonical structures."""
    b = OpenCategoricalBelief(name="x")
    b.update(category="software engineer")
    b.update(category="software developer")  # clusters with above
    assert b.evidence_log == ["software engineer", "software developer"]
    # Confirm it really did cluster (sanity check)
    assert len(b.canonicals) == 1


def test_open_categorical_multiple_updates_preserve_order():
    b = OpenCategoricalBelief(name="x")
    obs = ["dentist", "doctor", "physician", "dentist"]
    for o in obs:
        b.update(category=o)
    assert b.evidence_log == obs


# ============================================================
# Persistence round-trip (if persistence auto-handles dataclass fields)
# ============================================================


def test_belief_persistence_round_trip_preserves_evidence_log(tmp_path):
    """Save a network containing a belief, load it back, evidence_log
    on the round-tripped belief should match the original.

    Uses the real persistence API at brain.memory.persistence (operates
    on BeliefNetwork, not individual beliefs).
    """
    from brain.core.network import BeliefNetwork
    from brain.memory.persistence import load, save

    net = BeliefNetwork()
    b = Belief(name="age", mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for x in [25.0, 30.0, 28.0, 32.0]:
        b.update(evidence_value=x)
    net.add_belief(b)

    path = tmp_path / "network.json"
    save(net, path)
    loaded_net = load(path)

    loaded_belief = loaded_net.beliefs["age"]
    assert loaded_belief.evidence_log == [25.0, 30.0, 28.0, 32.0]


def test_old_format_loads_with_empty_evidence_log(tmp_path):
    """Loading a network JSON that lacks evidence_log on its beliefs
    (i.e. saved before Phase 4b.0) should restore beliefs with empty
    evidence_log, not crash. Validates backward compat.
    """
    import json

    from brain.core.network import BeliefNetwork
    from brain.memory.persistence import load, save

    # Build a network, save it, then strip the evidence_log key from
    # the on-disk JSON to simulate a pre-4b.0 save file.
    net = BeliefNetwork()
    b = Belief(name="old_belief", mu=5.0, kappa=10.0, nu=10.0, sigma_sq=2.0)
    for _ in range(9):
        b.update(evidence_value=5.0)
    net.add_belief(b)

    path = tmp_path / "network.json"
    save(net, path)

    # Surgically remove evidence_log fields from the saved JSON
    data = json.loads(path.read_text())

    # Walk the structure and remove any evidence_log keys we find
    def strip_evidence_log(obj):
        if isinstance(obj, dict):
            obj.pop("evidence_log", None)
            for v in obj.values():
                strip_evidence_log(v)
        elif isinstance(obj, list):
            for item in obj:
                strip_evidence_log(item)

    strip_evidence_log(data)
    path.write_text(json.dumps(data))

    # Load and check: evidence_log should default to [] on the belief
    loaded_net = load(path)
    loaded_belief = loaded_net.beliefs["old_belief"]
    assert loaded_belief.evidence_log == []
