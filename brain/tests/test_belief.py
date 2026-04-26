"""
Tests for the Belief atom.

These tests verify the active-inference math works correctly:
  1. Initial state — uncertain by default
  2. Single update — moves toward evidence
  3. Multiple updates — converges to true value
  4. Precision-weighted updates — high-precision evidence dominates
  5. Surprise — high for unexpected, low for expected
  6. Decay — precision shrinks over time
  7. Confidence monotonicity — more updates = more confident
  8. Numerical stability — handles edge cases
"""

import sys
import os
import math

# Add parent directory so we can import brain.core.belief
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.belief import Belief, EPSILON


def test_initial_state_is_uncertain():
    """A fresh belief should have essentially no information."""
    b = Belief(name="test")
    assert b.tau == EPSILON
    assert b.confidence() < 0.001  # essentially zero confidence
    assert b.is_uncertain(threshold=0.5)
    assert b.n_updates == 0
    print("  ✓ Initial state is uncertain")


def test_single_update_moves_toward_evidence():
    """One piece of evidence should pull the belief toward it."""
    b = Belief(name="test")
    initial_mu = b.mu
    
    b.update(evidence_value=10.0, evidence_precision=1.0)
    
    # Belief should have moved from initial (~0) toward 10
    assert b.mu > initial_mu
    assert b.mu <= 10.0
    assert b.n_updates == 1
    print(f"  ✓ Single update: μ moved from {initial_mu:.3f} → {b.mu:.3f} (toward 10)")


def test_multiple_updates_converge():
    """Repeated consistent evidence should converge to the true value."""
    b = Belief(name="user_age")
    true_value = 30.0
    
    for _ in range(50):
        b.update(evidence_value=true_value, evidence_precision=1.0)
    
    # After 50 updates around 30, belief should be very close to 30
    assert abs(b.mu - true_value) < 0.5, f"Expected μ near {true_value}, got {b.mu}"
    assert b.confidence() > 0.95  # very confident now
    print(f"  ✓ 50 updates converged: μ={b.mu:.3f}, confidence={b.confidence():.3f}")


def test_high_precision_evidence_dominates():
    """High-precision evidence should pull belief much harder than low-precision."""
    b = Belief(name="test")
    
    # First, weak evidence pulling toward 0
    b.update(evidence_value=0.0, evidence_precision=1.0)
    # Then, strong evidence pulling toward 100
    b.update(evidence_value=100.0, evidence_precision=1000.0)
    
    # Belief should be very close to 100, not split halfway
    assert b.mu > 95.0, f"High-precision evidence should dominate, but μ={b.mu}"
    print(f"  ✓ High-precision evidence dominates: μ={b.mu:.3f} (close to 100, not 50)")


def test_low_precision_evidence_barely_moves():
    """Low-precision evidence should barely move a confident belief."""
    b = Belief(name="test")
    
    # Build strong belief at 50
    for _ in range(100):
        b.update(evidence_value=50.0, evidence_precision=1.0)
    
    confident_mu = b.mu
    
    # Now hit it with low-precision contradictory evidence
    b.update(evidence_value=1000.0, evidence_precision=0.001)
    
    # Belief should barely budge from 50
    assert abs(b.mu - confident_mu) < 0.5, f"Low-precision evidence shouldn't move belief much"
    print(f"  ✓ Low-precision evidence ignored: μ stayed near {b.mu:.3f}")


def test_surprise_is_higher_for_unexpected_observations():
    """Observations far from belief mean should be more surprising."""
    b = Belief(name="test")
    
    # Build a confident belief at 50
    for _ in range(50):
        b.update(evidence_value=50.0, evidence_precision=1.0)
    
    surprise_expected = b.surprise(50.0)      # right at mean
    surprise_unexpected = b.surprise(100.0)   # far from mean
    
    assert surprise_unexpected > surprise_expected
    print(f"  ✓ Surprise scales with deviation: "
          f"expected={surprise_expected:.3f}, unexpected={surprise_unexpected:.3f}")


def test_decay_reduces_precision():
    """Precision should shrink with decay (uncertainty grows)."""
    b = Belief(name="test")
    
    for _ in range(20):
        b.update(evidence_value=50.0, evidence_precision=1.0)
    
    confident_tau = b.tau
    confident_conf = b.confidence()
    
    for _ in range(100):
        b.decay(rate=0.95)
    
    decayed_tau = b.tau
    decayed_conf = b.confidence()
    
    assert decayed_tau < confident_tau
    assert decayed_conf < confident_conf
    print(f"  ✓ Decay reduces confidence: {confident_conf:.3f} → {decayed_conf:.3f}")


def test_confidence_monotonic_with_consistent_evidence():
    """Each consistent update should increase confidence."""
    b = Belief(name="test")
    
    confidences = []
    for _ in range(10):
        b.update(evidence_value=42.0, evidence_precision=1.0)
        confidences.append(b.confidence())
    
    # Each confidence should be >= previous
    for i in range(1, len(confidences)):
        assert confidences[i] >= confidences[i-1] - 1e-9, \
            f"Confidence dropped at step {i}: {confidences[i-1]} → {confidences[i]}"
    
    print(f"  ✓ Confidence monotonic: {confidences[0]:.3f} → {confidences[-1]:.3f}")


def test_predict_returns_mean_and_uncertainty():
    """predict() should return current best guess and uncertainty."""
    b = Belief(name="test")
    
    # Uncertain belief should have huge uncertainty
    mu, sigma = b.predict()
    assert sigma == float('inf') or sigma > 1000
    
    # After updates, uncertainty should shrink
    for _ in range(50):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    
    mu, sigma = b.predict()
    assert abs(mu - 10.0) < 0.5
    assert sigma < 1.0  # should be quite certain now
    print(f"  ✓ Predict returns (μ={mu:.3f}, σ={sigma:.3f})")


def test_negative_precision_raises():
    """Negative evidence precision should raise an error."""
    b = Belief(name="test")
    try:
        b.update(evidence_value=10.0, evidence_precision=-1.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        print("  ✓ Negative precision correctly raises ValueError")


def test_invalid_decay_rate_raises():
    """Decay rate outside (0, 1] should raise."""
    b = Belief(name="test")
    
    # Rate of 0 — disallowed
    try:
        b.decay(rate=0.0)
        assert False, "Should have raised ValueError for rate=0"
    except ValueError:
        pass
    
    # Rate > 1 — disallowed
    try:
        b.decay(rate=1.5)
        assert False, "Should have raised ValueError for rate>1"
    except ValueError:
        pass
    
    print("  ✓ Invalid decay rates correctly raise ValueError")


def test_repr_is_readable():
    """The repr should be human-readable for debugging."""
    b = Belief(name="capital_of_france")
    b.update(evidence_value=42.0, evidence_precision=1.0)
    
    s = repr(b)
    assert "capital_of_france" in s
    assert "μ=" in s or "mu=" in s.lower()
    print(f"  ✓ Repr is readable: {s}")


def run_all_tests():
    """Run every test, print results."""
    tests = [
        test_initial_state_is_uncertain,
        test_single_update_moves_toward_evidence,
        test_multiple_updates_converge,
        test_high_precision_evidence_dominates,
        test_low_precision_evidence_barely_moves,
        test_surprise_is_higher_for_unexpected_observations,
        test_decay_reduces_precision,
        test_confidence_monotonic_with_consistent_evidence,
        test_predict_returns_mean_and_uncertainty,
        test_negative_precision_raises,
        test_invalid_decay_rate_raises,
        test_repr_is_readable,
    ]
    
    print("=" * 70)
    print("BELIEF ATOM TESTS")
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
