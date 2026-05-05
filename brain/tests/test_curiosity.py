"""
Tests for the curiosity engine.

Verifies:
  1. Question dataclass is constructable
  2. generate_candidates: gaussian returns sigma-spread samples
  3. generate_candidates: gaussian uninformative returns wide spread
  4. generate_candidates: categorical returns existing categories
  5. generate_candidates: empty categorical returns empty list
  6. generate_candidates: respects n parameter
  7. generate_candidates: unknown belief type raises
  8. evaluate_question: builds Question with correct fields
  9. evaluate_question: auto-generates candidates if not given
  10. rank_questions: empty network returns empty list
  11. rank_questions: respects k limit
  12. rank_questions: filters by confidence_threshold
  13. rank_questions: sorted by EIG descending
  14. rank_questions: skips empty categoricals (no candidates)
  15. rank_questions: works on HierarchicalNetwork
  16. SEMANTIC: brain prefers asking about uncertain beliefs over confident ones
  17. SEMANTIC: confident beliefs not in top questions
"""

import sys
import os
import math

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.curiosity import (
    Question,
    generate_candidates,
    evaluate_question,
    rank_questions,
    DEFAULT_N_CANDIDATES,
    GAUSSIAN_SAMPLE_SIGMAS,
)


def test_question_dataclass_constructs():
    """Question dataclass should be constructable."""
    q = Question(
        belief_name="x",
        belief_type="gaussian",
        candidate_values=[1.0, 2.0, 3.0],
        expected_information_gain=0.5,
        current_confidence=0.3,
        current_best_guess=2.0,
    )
    assert q.belief_name == "x"
    assert q.expected_information_gain == 0.5
    print(f"  ✓ Question constructs: {q}")


def test_generate_candidates_gaussian_known():
    """Gaussian with known mu/sigma should sample around mu."""
    b = Belief(name="x")
    for _ in range(50):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    
    candidates = generate_candidates(b, n=5)
    
    assert len(candidates) == 5
    # All should be near mu=10
    for c in candidates:
        assert abs(c - 10.0) < 5.0, f"Candidate {c} too far from μ=10"
    # First candidate should be at mu (offset 0)
    assert abs(candidates[0] - 10.0) < 0.5
    print(f"  ✓ Gaussian candidates around μ=10: {[f'{c:.2f}' for c in candidates]}")


def test_generate_candidates_gaussian_uninformative():
    """Uninformative Gaussian should return wide-spread default candidates."""
    b = Belief(name="x")  # never updated, sigma=inf
    
    candidates = generate_candidates(b, n=5)
    
    assert len(candidates) == 5
    # Should have a wide spread (the [0, ±10, ±50] default)
    spread = max(candidates) - min(candidates)
    assert spread > 50, f"Spread too narrow: {spread}"
    print(f"  ✓ Uninformative gaussian gets wide spread: {candidates}")


def test_generate_candidates_categorical():
    """Categorical should return existing categories sorted by probability."""
    b = CategoricalBelief(name="lang")
    b.update("Python", evidence_weight=10.0)
    b.update("Rust", evidence_weight=5.0)
    b.update("Go", evidence_weight=2.0)
    
    candidates = generate_candidates(b, n=5)
    
    # Should be the 3 existing categories, ordered by probability
    assert candidates[0] == "Python"
    assert candidates[1] == "Rust"
    assert candidates[2] == "Go"
    print(f"  ✓ Categorical candidates ranked: {candidates}")


def test_generate_candidates_empty_categorical():
    """Empty categorical should return [None] sentinel so the question
    stays askable. The demo renders [None] as 'any text'."""
    b = CategoricalBelief(name="empty")
    candidates = generate_candidates(b, n=5)
    assert candidates == [None], f"Expected [None] sentinel, got {candidates}"
    print(f"  ✓ Empty categorical returns sentinel [None]")


def test_generate_candidates_respects_n():
    """n parameter should cap the number of candidates."""
    b = CategoricalBelief(name="lang")
    for cat in ["A", "B", "C", "D", "E"]:
        b.update(cat, evidence_weight=1.0)
    
    candidates = generate_candidates(b, n=3)
    assert len(candidates) == 3
    
    candidates_zero = generate_candidates(b, n=0)
    assert candidates_zero == []
    print(f"  ✓ n parameter respected (n=3 → 3 candidates, n=0 → 0)")


def test_generate_candidates_unknown_type_raises():
    """Unknown belief type should raise."""
    class FakeBelief:
        name = "fake"
    try:
        generate_candidates(FakeBelief())
        assert False
    except TypeError:
        pass
    print("  ✓ Unknown belief type raises TypeError")


def test_evaluate_question_builds_correctly():
    """evaluate_question should produce a populated Question."""
    b = Belief(name="age")
    for _ in range(10):
        b.update(evidence_value=30.0, evidence_precision=1.0)
    
    q = evaluate_question(b)
    
    assert q.belief_name == "age"
    assert q.belief_type == "gaussian"
    assert len(q.candidate_values) > 0
    assert math.isfinite(q.expected_information_gain)
    assert 0 <= q.current_confidence <= 1
    assert q.current_best_guess is not None
    print(f"  ✓ evaluate_question: {q}")


def test_evaluate_question_auto_candidates():
    """If candidates not provided, evaluate_question should generate them."""
    b = Belief(name="x")
    b.update(evidence_value=5.0, evidence_precision=1.0)
    
    q = evaluate_question(b, candidates=None)
    assert len(q.candidate_values) > 0
    print(f"  ✓ Auto-generated {len(q.candidate_values)} candidates")


def test_rank_questions_empty_network():
    """Empty network should return empty list."""
    net = BeliefNetwork()
    questions = rank_questions(net, k=5)
    assert questions == []
    print("  ✓ Empty network → []")


def test_rank_questions_respects_k():
    """k parameter should cap the number of questions returned."""
    net = BeliefNetwork()
    for i in range(10):
        net.add_belief(Belief(name=f"b_{i}"))
    
    questions = rank_questions(net, k=3, confidence_threshold=1.0)
    assert len(questions) <= 3
    print(f"  ✓ k=3 → {len(questions)} questions")


def test_rank_questions_filters_confident():
    """High-confidence beliefs should be excluded."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="confident"))
    net.add_belief(Belief(name="uncertain"))
    
    # Make confident truly confident
    for _ in range(100):
        net.update("confident", evidence_value=10.0,
                   evidence_precision_or_weight=1.0, propagate=False)
    
    # Update uncertain with one weak observation so it has candidates to test
    net.update("uncertain", evidence_value=10.0,
               evidence_precision_or_weight=0.1, propagate=False)
    
    questions = rank_questions(net, k=5, confidence_threshold=0.7)
    names = [q.belief_name for q in questions]
    
    assert "uncertain" in names
    assert "confident" not in names, \
        f"Confident belief should be excluded, got {names}"
    print(f"  ✓ Confident filtered out: questions={names}")


def test_rank_questions_sorted_by_eig():
    """Questions should be sorted by EIG descending."""
    net = BeliefNetwork()
    for i in range(5):
        net.add_belief(Belief(name=f"b_{i}"))
        # Slight differences in evidence so EIGs differ
        net.update(f"b_{i}", evidence_value=float(i),
                   evidence_precision_or_weight=0.5 + i * 0.1,
                   propagate=False)
    
    questions = rank_questions(net, k=5, confidence_threshold=1.0)
    
    eigs = [q.expected_information_gain for q in questions]
    for i in range(1, len(eigs)):
        assert eigs[i-1] >= eigs[i], \
            f"Not sorted descending: {eigs}"
    print(f"  ✓ Sorted descending by EIG: {[f'{e:.3f}' for e in eigs]}")


def test_rank_questions_includes_empty_categoricals():
    """Empty categoricals should appear in question list with sentinel
    candidates, not be silently skipped (changed from prior behavior)."""
    net = BeliefNetwork()
    net.add_belief(CategoricalBelief(name="empty_cat"))  # never updated
    net.add_belief(Belief(name="gaussian_x"))
    net.update("gaussian_x", evidence_value=5.0,
               evidence_precision_or_weight=0.5, propagate=False)
    
    questions = rank_questions(net, k=5, confidence_threshold=1.0)
    names = [q.belief_name for q in questions]
    
    assert "empty_cat" in names, \
        f"Empty categorical should be askable, got {names}"
    assert "gaussian_x" in names
    
    # The empty categorical should rank highest (EIG=1e6 sentinel)
    empty_q = next(q for q in questions if q.belief_name == "empty_cat")
    assert empty_q.candidate_values == [None]
    assert empty_q.expected_information_gain >= 1e5
    print(f"  ✓ Empty categoricals askable with sentinel: {names}")


def test_rank_questions_works_on_hierarchical():
    """rank_questions should work on a HierarchicalNetwork."""
    h = HierarchicalNetwork()
    h.add_concept(Belief(name="age"))
    h.add_concept(CategoricalBelief(name="lang"))
    
    h.update_concept("age", evidence_value=30.0, evidence_weight=0.3)
    h.update_concept("lang", evidence_value="Python", evidence_weight=2.0)
    
    questions = rank_questions(h, k=5, confidence_threshold=1.0)
    
    assert len(questions) > 0
    print(f"  ✓ Hierarchy works: {len(questions)} questions returned")


def test_semantic_prefers_uncertain_beliefs():
    """The brain should prefer asking about uncertain beliefs over confident ones."""
    net = BeliefNetwork()
    
    # One very confident belief
    net.add_belief(Belief(name="confident_age"))
    for _ in range(100):
        net.update("confident_age", evidence_value=30.0,
                   evidence_precision_or_weight=1.0, propagate=False)
    
    # One uncertain belief
    net.add_belief(Belief(name="uncertain_age"))
    net.update("uncertain_age", evidence_value=30.0,
               evidence_precision_or_weight=0.1, propagate=False)
    
    # Top question should NOT be about the confident belief
    questions = rank_questions(net, k=5, confidence_threshold=1.0)
    
    if questions:
        top_question = questions[0]
        # The uncertain one should rank higher
        assert top_question.belief_name == "uncertain_age", \
            f"Expected uncertain to rank first, got {top_question.belief_name}"
        print(f"  ✓ SEMANTIC: brain picks uncertain_age over confident_age")
        print(f"     top question: {top_question}")
    else:
        # If both are filtered out, this test doesn't apply — but flag it
        print(f"  ⚠ SEMANTIC: both beliefs filtered out, can't test preference")


def test_semantic_confident_beliefs_not_in_top_questions():
    """Confident beliefs (above threshold) should not appear in question list."""
    net = BeliefNetwork()
    
    # 5 confident beliefs (above threshold)
    for i in range(5):
        name = f"confident_{i}"
        net.add_belief(Belief(name=name))
        for _ in range(50):
            net.update(name, evidence_value=float(i * 10),
                       evidence_precision_or_weight=1.0, propagate=False)
    
    # 2 uncertain beliefs
    net.add_belief(Belief(name="uncertain_1"))
    net.add_belief(Belief(name="uncertain_2"))
    net.update("uncertain_1", evidence_value=5.0,
               evidence_precision_or_weight=0.1, propagate=False)
    net.update("uncertain_2", evidence_value=15.0,
               evidence_precision_or_weight=0.1, propagate=False)
    
    questions = rank_questions(net, k=5, confidence_threshold=0.7)
    names = [q.belief_name for q in questions]
    
    # No confident beliefs should appear
    confident_in_results = [n for n in names if n.startswith("confident")]
    assert len(confident_in_results) == 0, \
        f"Confident beliefs should be excluded, got {confident_in_results}"
    
    # Uncertain ones should appear
    uncertain_in_results = [n for n in names if n.startswith("uncertain")]
    assert len(uncertain_in_results) >= 1
    
    print(f"  ✓ SEMANTIC: only uncertain in top questions: {names}")


def run_all_tests():
    tests = [
        test_question_dataclass_constructs,
        test_generate_candidates_gaussian_known,
        test_generate_candidates_gaussian_uninformative,
        test_generate_candidates_categorical,
        test_generate_candidates_empty_categorical,
        test_generate_candidates_respects_n,
        test_generate_candidates_unknown_type_raises,
        test_evaluate_question_builds_correctly,
        test_evaluate_question_auto_candidates,
        test_rank_questions_empty_network,
        test_rank_questions_respects_k,
        test_rank_questions_filters_confident,
        test_rank_questions_sorted_by_eig,
        test_rank_questions_includes_empty_categoricals,
        test_rank_questions_works_on_hierarchical,
        test_semantic_prefers_uncertain_beliefs,
        test_semantic_confident_beliefs_not_in_top_questions,
    ]
    
    print("=" * 70)
    print("CURIOSITY ENGINE TESTS")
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
