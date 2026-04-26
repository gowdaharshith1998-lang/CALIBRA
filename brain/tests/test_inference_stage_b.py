"""
Tests for active inference Stage B: joint observations and predictions.

Verifies:
  1. Empty joint observation does nothing
  2. Single-observation joint matches direct update
  3. Multi-observation joint applies all evidence
  4. Joint observation propagates to neighbors after all direct updates
  5. Joint observation surprise dict includes all updated beliefs
  6. Joint observation: unknown belief raises KeyError
  7. Joint observation: negative weight raises ValueError
  8. predict_observation returns gaussian dict for Belief
  9. predict_observation returns categorical dict for CategoricalBelief
  10. predict_observation: unknown belief raises KeyError
  11. predict_observation reflects current belief state (not stale)
  12. predict_all returns all beliefs by default
  13. predict_all only_uncertain filters by threshold
  14. Joint vs sequential: same evidence produces same direct beliefs
  15. Works on HierarchicalNetwork
"""

import sys
import os
import math

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.inference import (
    Observation,
    joint_observation,
    predict_observation,
    predict_all,
)


def test_empty_joint_observation_does_nothing():
    """Joint with empty list should not error and produce no updates."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    
    surprises = joint_observation(net, [])
    assert surprises == {}
    assert net.get("x").n_updates == 0
    print("  ✓ Empty joint observation is a no-op")


def test_single_observation_matches_direct_update():
    """A joint with 1 observation should produce same belief state as direct update."""
    net1 = BeliefNetwork()
    net1.add_belief(Belief(name="x"))
    
    net2 = BeliefNetwork()
    net2.add_belief(Belief(name="x"))
    
    # Direct path
    net1.update("x", evidence_value=10.0,
                evidence_precision_or_weight=2.0, propagate=False)
    
    # Joint path
    joint_observation(net2, [Observation("x", 10.0, 2.0)], propagate=False)
    
    b1 = net1.get("x")
    b2 = net2.get("x")
    assert b1.mu == b2.mu, f"mu mismatch: {b1.mu} vs {b2.mu}"
    assert b1.tau == b2.tau, f"tau mismatch: {b1.tau} vs {b2.tau}"
    print(f"  ✓ Single-obs joint matches direct: μ={b1.mu:.3f}, τ={b1.tau:.3f}")


def test_multi_observation_applies_all():
    """Multiple observations should all be applied."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="age"))
    net.add_belief(CategoricalBelief(name="name"))
    net.add_belief(CategoricalBelief(name="role"))
    
    joint_observation(net, [
        Observation("age", 30.0, 2.0),
        Observation("name", "Hg", 5.0),
        Observation("role", "founder", 3.0),
    ], propagate=False)
    
    assert net.get("age").n_updates == 1
    assert net.get("name").n_updates == 1
    assert net.get("role").n_updates == 1
    assert "Hg" in net.get("name").alphas
    assert "founder" in net.get("role").alphas
    print(f"  ✓ All 3 observations applied")


def test_joint_propagates_after_direct_updates():
    """Propagation should reach neighbors after all direct updates run."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    net.add_belief(Belief(name="c"))
    
    net.connect("a", "c", weight=0.8)
    net.connect("b", "c", weight=0.6)
    
    joint_observation(net, [
        Observation("a", 10.0, 2.0),
        Observation("b", 20.0, 3.0),
    ], propagate=True)
    
    # c should have been touched by both propagations
    c = net.get("c")
    assert c.n_updates == 2, \
        f"c should have 2 propagated updates, got {c.n_updates}"
    print(f"  ✓ Propagation reached c twice (from a, then b): n={c.n_updates}")


def test_joint_surprise_dict_includes_all_updated():
    """Surprise dict should contain entries for all updated beliefs."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    net.add_belief(Belief(name="y"))
    net.connect("x", "y", weight=0.5)
    
    surprises = joint_observation(net, [
        Observation("x", 5.0, 1.0),
    ], propagate=True)
    
    assert "x" in surprises
    assert "y" in surprises  # propagated
    print(f"  ✓ Surprise dict: {sorted(surprises.keys())}")


def test_joint_unknown_belief_raises():
    """Referencing a missing belief should raise before any updates."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    
    try:
        joint_observation(net, [
            Observation("x", 1.0, 1.0),
            Observation("nonexistent", 2.0, 1.0),
        ])
        assert False, "Should have raised"
    except KeyError:
        pass
    
    # x should NOT have been updated (validation must run before any updates)
    assert net.get("x").n_updates == 0, \
        "Validation should fail before any updates run"
    print("  ✓ Unknown belief raises before any updates")


def test_joint_negative_weight_raises():
    """Negative weight should be rejected."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    
    try:
        joint_observation(net, [Observation("x", 1.0, -1.0)])
        assert False
    except ValueError:
        pass
    print("  ✓ Negative weight raises")


def test_predict_observation_gaussian():
    """Gaussian prediction should return mu, sigma, confidence."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="age"))
    
    for _ in range(20):
        net.update("age", evidence_value=30.0,
                   evidence_precision_or_weight=1.0, propagate=False)
    
    pred = predict_observation(net, "age")
    
    assert pred["type"] == "gaussian"
    assert "mu" in pred
    assert "sigma" in pred
    assert "confidence" in pred
    assert abs(pred["mu"] - 30.0) < 0.5
    assert pred["sigma"] < 1.0  # confident
    assert 0 < pred["confidence"] < 1
    print(f"  ✓ Gaussian prediction: μ={pred['mu']:.3f}, σ={pred['sigma']:.3f}")


def test_predict_observation_categorical():
    """Categorical prediction should return distribution + best."""
    net = BeliefNetwork()
    net.add_belief(CategoricalBelief(name="lang"))
    
    net.update("lang", evidence_value="Python",
               evidence_precision_or_weight=10.0, propagate=False)
    net.update("lang", evidence_value="Rust",
               evidence_precision_or_weight=3.0, propagate=False)
    
    pred = predict_observation(net, "lang")
    
    assert pred["type"] == "categorical"
    assert "distribution" in pred
    assert "best" in pred
    assert "confidence" in pred
    assert pred["best"][0] == "Python"  # most likely
    assert pred["distribution"]["Python"] > pred["distribution"]["Rust"]
    print(f"  ✓ Categorical prediction: best={pred['best']}, "
          f"dist={pred['distribution']}")


def test_predict_unknown_raises():
    """Predicting for an unknown belief should raise KeyError."""
    net = BeliefNetwork()
    try:
        predict_observation(net, "nonexistent")
        assert False
    except KeyError:
        pass
    print("  ✓ Unknown belief in predict raises KeyError")


def test_predict_reflects_current_state():
    """Prediction should change as belief updates — not stale."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    
    # First prediction with no info
    pred1 = predict_observation(net, "x")
    sigma1 = pred1["sigma"]
    
    # Update belief
    for _ in range(20):
        net.update("x", evidence_value=42.0,
                   evidence_precision_or_weight=1.0, propagate=False)
    
    # Second prediction should be much more certain
    pred2 = predict_observation(net, "x")
    sigma2 = pred2["sigma"]
    
    assert sigma2 < sigma1, \
        f"Sigma should shrink after updates: {sigma1} → {sigma2}"
    assert abs(pred2["mu"] - 42.0) < 0.5
    print(f"  ✓ Prediction reflects state: σ {sigma1} → {sigma2:.3f}")


def test_predict_all_returns_all():
    """predict_all should produce one prediction per belief."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(CategoricalBelief(name="b"))
    net.add_belief(Belief(name="c"))
    
    preds = predict_all(net)
    assert len(preds) == 3
    assert "a" in preds
    assert "b" in preds
    assert "c" in preds
    assert preds["a"]["type"] == "gaussian"
    assert preds["b"]["type"] == "categorical"
    print(f"  ✓ predict_all returns all 3")


def test_predict_all_only_uncertain():
    """only_uncertain should filter to low-confidence beliefs."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="confident"))
    net.add_belief(Belief(name="uncertain"))
    
    # Make confident high-confidence
    for _ in range(50):
        net.update("confident", evidence_value=10.0,
                   evidence_precision_or_weight=1.0, propagate=False)
    # Leave uncertain alone
    
    preds = predict_all(net, only_uncertain=True, threshold=0.5)
    
    assert "uncertain" in preds
    assert "confident" not in preds
    print(f"  ✓ Only uncertain returned: {list(preds.keys())}")


def test_joint_vs_sequential_same_direct_results():
    """For direct updates only (no propagation), joint should match
    sequential individual updates."""
    
    # Joint network
    net_joint = BeliefNetwork()
    net_joint.add_belief(Belief(name="a"))
    net_joint.add_belief(Belief(name="b"))
    
    joint_observation(net_joint, [
        Observation("a", 10.0, 2.0),
        Observation("b", 20.0, 3.0),
    ], propagate=False)
    
    # Sequential network
    net_seq = BeliefNetwork()
    net_seq.add_belief(Belief(name="a"))
    net_seq.add_belief(Belief(name="b"))
    
    net_seq.update("a", evidence_value=10.0,
                   evidence_precision_or_weight=2.0, propagate=False)
    net_seq.update("b", evidence_value=20.0,
                   evidence_precision_or_weight=3.0, propagate=False)
    
    a_j = net_joint.get("a")
    b_j = net_joint.get("b")
    a_s = net_seq.get("a")
    b_s = net_seq.get("b")
    
    assert a_j.mu == a_s.mu and a_j.tau == a_s.tau
    assert b_j.mu == b_s.mu and b_j.tau == b_s.tau
    print(f"  ✓ Joint matches sequential (no propagation): "
          f"a μ={a_j.mu:.3f}, b μ={b_j.mu:.3f}")


def test_works_on_hierarchical_network():
    """Joint observations and predictions should work on hierarchies."""
    h = HierarchicalNetwork()
    h.add_concept(Belief(name="age_concept"))
    h.add_concept(CategoricalBelief(name="name_concept"))
    h.connect_concepts("age_concept", "name_concept", weight=0.4)
    
    joint_observation(h, [
        Observation("age_concept", 30.0, 2.0),
        Observation("name_concept", "Hg", 5.0),
    ], propagate=True)
    
    pred_age = predict_observation(h, "age_concept")
    pred_name = predict_observation(h, "name_concept")
    
    assert pred_age["type"] == "gaussian"
    assert pred_name["type"] == "categorical"
    assert pred_name["best"][0] == "Hg"
    print(f"  ✓ HierarchicalNetwork works: "
          f"age μ={pred_age['mu']:.3f}, name={pred_name['best']}")


def run_all_tests():
    tests = [
        test_empty_joint_observation_does_nothing,
        test_single_observation_matches_direct_update,
        test_multi_observation_applies_all,
        test_joint_propagates_after_direct_updates,
        test_joint_surprise_dict_includes_all_updated,
        test_joint_unknown_belief_raises,
        test_joint_negative_weight_raises,
        test_predict_observation_gaussian,
        test_predict_observation_categorical,
        test_predict_unknown_raises,
        test_predict_reflects_current_state,
        test_predict_all_returns_all,
        test_predict_all_only_uncertain,
        test_joint_vs_sequential_same_direct_results,
        test_works_on_hierarchical_network,
    ]
    
    print("=" * 70)
    print("ACTIVE INFERENCE TESTS (Stage B: joint obs + predictions)")
    print("=" * 70)
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ {test.__name__} ERROR: {type(e).__name__}: {e}")
            failed += 1
    
    print("=" * 70)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 70)
    
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    run_all_tests()
