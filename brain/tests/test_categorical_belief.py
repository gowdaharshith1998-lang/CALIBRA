"""
Tests for CategoricalBelief.

Verifies Dirichlet-Categorical math:
  1. Empty belief is maximally uncertain
  2. First observation creates a category
  3. Repeated observations concentrate probability
  4. Multiple categories distribute probability correctly
  5. Heavy evidence dominates light evidence
  6. Surprise high for low-probability observations
  7. Surprise infinite for unseen categories
  8. Decay shrinks all alphas proportionally
  9. Decay does not change relative probabilities
  10. Confidence increases with concentration
  11. Top-k returns sorted predictions
  12. Invalid inputs raise
  13. Repr is readable
"""

import sys
import os
import math

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.categorical_belief import CategoricalBelief, ALPHA_FLOOR


def test_empty_belief_is_uncertain():
    """A fresh categorical belief has no information."""
    b = CategoricalBelief(name="favorite_color")
    assert b.total_alpha() == 0.0
    assert b.n_updates == 0
    cat, prob = b.predict()
    assert cat is None
    assert prob == 0.0
    print("  ✓ Empty belief is uncertain")


def test_first_observation_creates_category():
    """Observing a new category should create it with proper alpha."""
    b = CategoricalBelief(name="capital")
    b.update(category="Paris", evidence_weight=1.0)
    
    assert "Paris" in b.alphas
    assert b.n_updates == 1
    cat, prob = b.predict()
    assert cat == "Paris"
    assert prob == 1.0  # only category seen so far
    print(f"  ✓ First observation: predict={cat} at p={prob:.3f}")


def test_repeated_observations_concentrate_probability():
    """Repeated evidence should make the brain more confident."""
    b = CategoricalBelief(name="capital_of_france")
    
    initial_conf = b.confidence()
    
    for _ in range(20):
        b.update(category="Paris", evidence_weight=1.0)
    
    final_conf = b.confidence()
    cat, prob = b.predict()
    
    assert cat == "Paris"
    assert prob > 0.9
    assert final_conf >= initial_conf
    print(f"  ✓ 20 observations: p(Paris)={prob:.3f}, confidence={final_conf:.3f}")


def test_multiple_categories_distribute_correctly():
    """Mixed evidence should produce proportional probabilities."""
    b = CategoricalBelief(name="favorite_lang")
    
    # 10 Python, 5 Rust, 1 JavaScript
    for _ in range(10):
        b.update(category="Python", evidence_weight=1.0)
    for _ in range(5):
        b.update(category="Rust", evidence_weight=1.0)
    for _ in range(1):
        b.update(category="JavaScript", evidence_weight=1.0)
    
    probs = b.probabilities()
    
    # Python should be most likely
    assert probs["Python"] > probs["Rust"]
    assert probs["Rust"] > probs["JavaScript"]
    
    # Rough proportions (with prior alpha smoothing)
    # Python: ~10/16, Rust: ~5/16, JS: ~1/16
    assert 0.5 < probs["Python"] < 0.7, f"Python prob unexpected: {probs['Python']}"
    print(f"  ✓ Distribution: Python={probs['Python']:.2f}, "
          f"Rust={probs['Rust']:.2f}, JS={probs['JavaScript']:.2f}")


def test_heavy_evidence_dominates_light():
    """High-weight evidence should pull the distribution harder."""
    b = CategoricalBelief(name="test")
    
    # 100 weak observations of A
    for _ in range(100):
        b.update(category="A", evidence_weight=0.1)
    # 1 strong observation of B
    b.update(category="B", evidence_weight=50.0)
    
    probs = b.probabilities()
    # B should win despite fewer observations
    assert probs["B"] > probs["A"], f"B should dominate, but A={probs['A']}, B={probs['B']}"
    print(f"  ✓ Heavy evidence dominates: A={probs['A']:.3f}, B={probs['B']:.3f}")


def test_surprise_high_for_low_probability():
    """Surprise should be high for observations the brain didn't expect."""
    b = CategoricalBelief(name="test")
    
    # Build strong belief that "yes" is the answer
    for _ in range(100):
        b.update(category="yes", evidence_weight=1.0)
    b.update(category="no", evidence_weight=1.0)  # one stray "no"
    
    surprise_yes = b.surprise("yes")
    surprise_no = b.surprise("no")
    
    assert surprise_no > surprise_yes
    print(f"  ✓ Surprise scales: surprise(yes)={surprise_yes:.3f}, surprise(no)={surprise_no:.3f}")


def test_surprise_infinite_for_unseen():
    """Observing a never-before-seen category should be maximally surprising."""
    b = CategoricalBelief(name="test")
    b.update(category="known", evidence_weight=10.0)
    
    surprise_unseen = b.surprise("never_seen_before")
    assert surprise_unseen == float('inf')
    print(f"  ✓ Unseen category gives infinite surprise")


def test_decay_shrinks_alphas():
    """Decay should reduce all alpha values."""
    b = CategoricalBelief(name="test")
    
    for _ in range(10):
        b.update(category="A", evidence_weight=1.0)
        b.update(category="B", evidence_weight=1.0)
    
    total_before = b.total_alpha()
    
    for _ in range(10):
        b.decay(rate=0.9)
    
    total_after = b.total_alpha()
    
    assert total_after < total_before
    print(f"  ✓ Decay shrinks total alpha: {total_before:.2f} → {total_after:.2f}")


def test_decay_preserves_relative_probabilities():
    """Decay shrinks all alphas proportionally — relative probs unchanged."""
    b = CategoricalBelief(name="test")
    
    for _ in range(20):
        b.update(category="A", evidence_weight=1.0)
    for _ in range(5):
        b.update(category="B", evidence_weight=1.0)
    
    probs_before = b.probabilities()
    
    for _ in range(50):
        b.decay(rate=0.95)
    
    probs_after = b.probabilities()
    
    # Ratios should be preserved (within numerical tolerance)
    for cat in probs_before:
        assert abs(probs_before[cat] - probs_after[cat]) < 0.01, \
            f"Probability shifted for {cat}: {probs_before[cat]} → {probs_after[cat]}"
    print(f"  ✓ Decay preserves relative probabilities")


def test_confidence_increases_with_concentration():
    """A concentrated distribution should be more confident than a uniform one."""
    b_uniform = CategoricalBelief(name="uniform")
    for _ in range(5):
        b_uniform.update(category="A", evidence_weight=1.0)
        b_uniform.update(category="B", evidence_weight=1.0)
        b_uniform.update(category="C", evidence_weight=1.0)
    
    b_concentrated = CategoricalBelief(name="concentrated")
    for _ in range(15):
        b_concentrated.update(category="A", evidence_weight=1.0)
    b_concentrated.update(category="B", evidence_weight=1.0)
    b_concentrated.update(category="C", evidence_weight=1.0)
    
    conf_uniform = b_uniform.confidence()
    conf_concentrated = b_concentrated.confidence()
    
    assert conf_concentrated > conf_uniform
    print(f"  ✓ Concentration → confidence: uniform={conf_uniform:.3f}, "
          f"concentrated={conf_concentrated:.3f}")


def test_top_k_returns_sorted():
    """top_k should return categories sorted by probability descending."""
    b = CategoricalBelief(name="test")
    b.update(category="C", evidence_weight=2.0)
    b.update(category="A", evidence_weight=10.0)
    b.update(category="B", evidence_weight=5.0)
    
    top3 = b.top_k(3)
    
    assert top3[0][0] == "A"
    assert top3[1][0] == "B"
    assert top3[2][0] == "C"
    # Probabilities should be descending
    assert top3[0][1] > top3[1][1] > top3[2][1]
    print(f"  ✓ top_k sorted: {top3}")


def test_invalid_inputs_raise():
    """Bad inputs should fail loudly."""
    b = CategoricalBelief(name="test")
    
    # Negative evidence weight
    try:
        b.update(category="A", evidence_weight=-1.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    
    # Decay rate of 0
    try:
        b.decay(rate=0.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    
    # Decay rate > 1
    try:
        b.decay(rate=2.0)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    
    print("  ✓ Invalid inputs correctly raise ValueError")


def test_repr_is_readable():
    """The repr should be human-readable."""
    b = CategoricalBelief(name="favorite_color")
    b.update(category="blue", evidence_weight=5.0)
    b.update(category="red", evidence_weight=2.0)
    
    s = repr(b)
    assert "favorite_color" in s
    assert "blue" in s
    print(f"  ✓ Repr is readable: {s}")


def run_all_tests():
    tests = [
        test_empty_belief_is_uncertain,
        test_first_observation_creates_category,
        test_repeated_observations_concentrate_probability,
        test_multiple_categories_distribute_correctly,
        test_heavy_evidence_dominates_light,
        test_surprise_high_for_low_probability,
        test_surprise_infinite_for_unseen,
        test_decay_shrinks_alphas,
        test_decay_preserves_relative_probabilities,
        test_confidence_increases_with_concentration,
        test_top_k_returns_sorted,
        test_invalid_inputs_raise,
        test_repr_is_readable,
    ]
    
    print("=" * 70)
    print("CATEGORICAL BELIEF TESTS")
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
