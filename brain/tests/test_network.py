"""
Tests for BeliefNetwork.

Verifies graph behavior:
  1. Empty network state
  2. Add and retrieve beliefs
  3. Duplicate name raises
  4. Connect beliefs (symmetric edges)
  5. Self-connection raises
  6. Connect non-existent belief raises
  7. Edge weight bounds enforced
  8. Direct update works without propagation
  9. Propagation reaches connected neighbors
  10. Propagation respects edge weight (heavier edges = stronger updates)
  11. Type filtering: numerical evidence skips categorical neighbors
  12. Disconnect removes edges
  13. Decay all reduces precision across all beliefs
  14. Decay edges removes weak edges below floor
  15. Mixed continuous + categorical network works
  16. Multi-hop: A→B→C only directly updates A and B (no transitive propagation)
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork, EDGE_FLOOR, PROPAGATION_FACTOR


def test_empty_network():
    """A new network should have no beliefs and no edges."""
    net = BeliefNetwork()
    n_nodes, n_edges = net.size()
    assert n_nodes == 0
    assert n_edges == 0
    print(f"  ✓ Empty network: {n_nodes} nodes, {n_edges} edges")


def test_add_and_retrieve():
    """We can add a belief and get it back."""
    net = BeliefNetwork()
    b = Belief(name="user_age")
    net.add_belief(b)
    
    assert net.has("user_age")
    assert net.get("user_age") is b  # same object
    assert net.get("nonexistent") is None
    print("  ✓ Add and retrieve works")


def test_duplicate_name_raises():
    """Adding two beliefs with the same name should fail."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    try:
        net.add_belief(Belief(name="x"))
        assert False, "Should have raised"
    except ValueError:
        pass
    print("  ✓ Duplicate name correctly raises")


def test_connect_creates_symmetric_edge():
    """Connecting A to B should create edges in both directions."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="paris"))
    net.add_belief(Belief(name="france"))
    
    net.connect("paris", "france", weight=0.8)
    
    assert net.edge_weight("paris", "france") == 0.8
    assert net.edge_weight("france", "paris") == 0.8  # symmetric
    
    n_nodes, n_edges = net.size()
    assert n_nodes == 2
    assert n_edges == 1  # one undirected edge
    print(f"  ✓ Edge is symmetric, weight=0.8")


def test_self_connection_raises():
    """Cannot connect a belief to itself."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    try:
        net.connect("x", "x", weight=0.5)
        assert False, "Should have raised"
    except ValueError:
        pass
    print("  ✓ Self-connection raises")


def test_connect_nonexistent_raises():
    """Connecting to a missing belief raises KeyError."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="x"))
    try:
        net.connect("x", "nonexistent", weight=0.5)
        assert False, "Should have raised"
    except KeyError:
        pass
    print("  ✓ Missing belief raises KeyError")


def test_edge_weight_bounds():
    """Edge weight must be in [0, 1]."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    
    try:
        net.connect("a", "b", weight=-0.1)
        assert False
    except ValueError:
        pass
    
    try:
        net.connect("a", "b", weight=1.5)
        assert False
    except ValueError:
        pass
    
    print("  ✓ Edge weight bounds enforced")


def test_direct_update_no_propagation():
    """Update with propagate=False should only touch the target belief."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="paris"))
    net.add_belief(Belief(name="france"))
    net.connect("paris", "france", weight=0.9)
    
    surprises = net.update("paris", evidence_value=10.0,
                           evidence_precision_or_weight=1.0, propagate=False)
    
    assert "paris" in surprises
    assert "france" not in surprises
    
    # France's belief should be untouched
    france = net.get("france")
    assert france.n_updates == 0
    print("  ✓ propagate=False isolates update")


def test_propagation_reaches_neighbors():
    """Update with propagate=True should weakly update neighbors with lower precision."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="paris"))
    net.add_belief(Belief(name="france"))
    net.connect("paris", "france", weight=0.8)
    
    net.update("paris", evidence_value=10.0,
               evidence_precision_or_weight=1.0, propagate=True)
    
    france = net.get("france")
    paris = net.get("paris")
    
    # France should have been touched
    assert france.n_updates == 1
    # France's PRECISION should be lower than Paris's (weaker update)
    # Expected: France gets precision = 1.0 * 0.8 * 0.2 = 0.16, Paris gets 1.0
    assert france.tau < paris.tau, f"France tau={france.tau} should be < Paris tau={paris.tau}"
    # Specifically: France tau should be ~0.16 + epsilon
    assert 0.1 < france.tau < 0.3, f"France tau={france.tau} out of expected range"
    print(f"  ✓ Propagation reached france with weaker precision: "
          f"paris τ={paris.tau:.3f}, france τ={france.tau:.3f}")


def test_propagation_respects_edge_weight():
    """Stronger edges should produce higher-precision neighbor updates.
    
    Note: mu converges to the evidence value regardless of precision when
    starting from a maximally uncertain prior (tau ≈ 0). The signal lives
    in tau (precision/confidence), not in mu. That is correct active-inference
    behavior — a single observation pulls an uncertain belief all the way
    to the observation, but the resulting confidence depends on evidence weight.
    """
    net = BeliefNetwork()
    net.add_belief(Belief(name="source"))
    net.add_belief(Belief(name="strong_neighbor"))
    net.add_belief(Belief(name="weak_neighbor"))
    
    net.connect("source", "strong_neighbor", weight=0.9)
    net.connect("source", "weak_neighbor", weight=0.1)
    
    net.update("source", evidence_value=100.0,
               evidence_precision_or_weight=10.0, propagate=True)
    
    strong = net.get("strong_neighbor")
    weak = net.get("weak_neighbor")
    
    # Precision is what carries the signal, not mu.
    # Strong: precision = 10 * 0.9 * 0.2 = 1.8
    # Weak:   precision = 10 * 0.1 * 0.2 = 0.2
    # Ratio should be ~9x
    assert strong.tau > weak.tau, \
        f"Strong neighbor tau={strong.tau} should exceed weak tau={weak.tau}"
    
    ratio = strong.tau / weak.tau
    assert 8.0 < ratio < 10.0, \
        f"Tau ratio expected ~9x, got {ratio:.2f}"
    
    # Confidence should differ accordingly
    assert strong.confidence() > weak.confidence()
    print(f"  ✓ Edge weight scales propagation: "
          f"strong τ={strong.tau:.3f} ({strong.confidence():.2f}), "
          f"weak τ={weak.tau:.3f} ({weak.confidence():.2f}), "
          f"ratio={ratio:.2f}x")


def test_type_filtering_skips_mismatched_neighbors():
    """Numerical evidence should not propagate to categorical neighbors."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="temperature"))           # continuous
    net.add_belief(CategoricalBelief(name="user_name"))   # categorical
    net.connect("temperature", "user_name", weight=0.5)
    
    net.update("temperature", evidence_value=72.0,
               evidence_precision_or_weight=1.0, propagate=True)
    
    user_name = net.get("user_name")
    # The categorical neighbor shouldn't have been touched
    assert user_name.n_updates == 0
    assert len(user_name.alphas) == 0
    print("  ✓ Type filtering: numerical evidence skipped categorical neighbor")


def test_disconnect_removes_edge():
    """Disconnect should remove the edge in both directions."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    net.connect("a", "b", weight=0.7)
    
    assert net.edge_weight("a", "b") == 0.7
    
    net.disconnect("a", "b")
    
    assert net.edge_weight("a", "b") == 0.0
    assert net.edge_weight("b", "a") == 0.0
    print("  ✓ Disconnect removes edge bidirectionally")


def test_decay_all_reduces_precision():
    """decay_all should reduce precision on every belief."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    
    # Build precision via updates
    for _ in range(20):
        net.update("a", evidence_value=10.0, evidence_precision_or_weight=1.0,
                   propagate=False)
        net.update("b", evidence_value=20.0, evidence_precision_or_weight=1.0,
                   propagate=False)
    
    tau_a_before = net.get("a").tau
    tau_b_before = net.get("b").tau
    
    for _ in range(50):
        net.decay_all(rate=0.95)
    
    assert net.get("a").tau < tau_a_before
    assert net.get("b").tau < tau_b_before
    print(f"  ✓ decay_all shrunk all beliefs")


def test_decay_edges_removes_weak():
    """Edges decayed below EDGE_FLOOR should be removed."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    net.connect("a", "b", weight=0.01)  # already weak
    
    # Decay edges aggressively
    for _ in range(100):
        net.decay_all(rate=0.5, decay_edges=True)
    
    # Edge should now be gone
    assert net.edge_weight("a", "b") == 0.0
    n_nodes, n_edges = net.size()
    assert n_edges == 0
    print("  ✓ Weak edges removed below floor")


def test_mixed_network():
    """A network with both belief types should work end-to-end."""
    net = BeliefNetwork()
    
    # Add: a numerical belief about user age, a categorical about user name,
    # and a categorical about user's favorite language
    net.add_belief(Belief(name="user_age"))
    net.add_belief(CategoricalBelief(name="user_name"))
    net.add_belief(CategoricalBelief(name="favorite_language"))
    
    # Name and language are conceptually associated
    net.connect("user_name", "favorite_language", weight=0.6)
    
    # Update name with categorical evidence — should propagate to language
    net.update("user_name", evidence_value="Hg",
               evidence_precision_or_weight=5.0, propagate=True)
    
    # Update age — should NOT propagate to anything (no edges from age)
    net.update("user_age", evidence_value=30.0,
               evidence_precision_or_weight=2.0, propagate=True)
    
    n_nodes, n_edges = net.size()
    assert n_nodes == 3
    assert n_edges == 1
    
    age = net.get("user_age")
    name = net.get("user_name")
    
    assert age.n_updates == 1
    assert name.n_updates == 1
    assert "Hg" in name.alphas
    print(f"  ✓ Mixed network works: {repr(net)}")


def test_no_transitive_propagation():
    """A→B should not propagate further to C connected to B.
    
    Single-hop only by design — preventsavalanche updates.
    """
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    net.add_belief(Belief(name="c"))
    
    net.connect("a", "b", weight=0.9)
    net.connect("b", "c", weight=0.9)
    # A and C are not directly connected
    
    net.update("a", evidence_value=100.0,
               evidence_precision_or_weight=10.0, propagate=True)
    
    a = net.get("a")
    b = net.get("b")
    c = net.get("c")
    
    # A and B should have updates, C should NOT
    assert a.n_updates == 1
    assert b.n_updates == 1
    assert c.n_updates == 0, \
        f"C should not be transitively updated, but n_updates={c.n_updates}"
    print(f"  ✓ Single-hop propagation only: A={a.n_updates}, "
          f"B={b.n_updates}, C={c.n_updates}")


def run_all_tests():
    tests = [
        test_empty_network,
        test_add_and_retrieve,
        test_duplicate_name_raises,
        test_connect_creates_symmetric_edge,
        test_self_connection_raises,
        test_connect_nonexistent_raises,
        test_edge_weight_bounds,
        test_direct_update_no_propagation,
        test_propagation_reaches_neighbors,
        test_propagation_respects_edge_weight,
        test_type_filtering_skips_mismatched_neighbors,
        test_disconnect_removes_edge,
        test_decay_all_reduces_precision,
        test_decay_edges_removes_weak,
        test_mixed_network,
        test_no_transitive_propagation,
    ]
    
    print("=" * 70)
    print("BELIEF NETWORK TESTS")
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
