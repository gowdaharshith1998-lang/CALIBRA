"""
Tests for HierarchicalNetwork.

Verifies the layered architecture rules:
  1. Empty hierarchy state
  2. Add memory and concept nodes with correct levels
  3. level_of returns correct level
  4. link_to_concept requires memory→concept direction (not concept→memory)
  5. link_to_concept rejects unknown nodes
  6. connect_concepts requires both ends to be concepts
  7. update_memory propagates evidence UP to parent concept
  8. update_memory aggregation strength matches expected math
  9. update_concept propagates sideways to other concepts
  10. update_concept does NOT flow down to memories
  11. Memory updates do NOT propagate sideways to other memories
  12. memories_supporting returns correct list
  13. concept_for returns parent concept
  14. update_memory on non-memory raises
  15. update_concept on non-concept raises
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork, HIERARCHY_AGGREGATION_FACTOR
from brain.core.network import PROPAGATION_FACTOR


def test_empty_hierarchy():
    """A new hierarchy should have no nodes."""
    h = HierarchicalNetwork()
    s = h.size()
    assert s["memories"] == 0
    assert s["concepts"] == 0
    assert s["parent_edges"] == 0
    assert s["sideways_edges"] == 0
    print("  ✓ Empty hierarchy")


def test_add_memory_and_concept():
    """Adding nodes should tag them with the correct level."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="event_1"))
    h.add_concept(CategoricalBelief(name="user_name"))
    
    assert h.level_of("event_1") == "memory"
    assert h.level_of("user_name") == "concept"
    
    s = h.size()
    assert s["memories"] == 1
    assert s["concepts"] == 1
    print("  ✓ Add memory/concept with correct levels")


def test_link_to_concept_requires_correct_levels():
    """Linking should fail if memory/concept levels are wrong."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    h.add_concept(Belief(name="c"))
    
    # Correct direction works
    h.link_to_concept("m", "c", weight=0.5)
    assert h.concept_for("m") == "c"
    
    # Backwards (concept as memory, memory as concept) should fail
    h2 = HierarchicalNetwork()
    h2.add_memory(Belief(name="m"))
    h2.add_concept(Belief(name="c"))
    try:
        h2.link_to_concept("c", "m", weight=0.5)  # wrong order
        assert False, "Should have raised"
    except ValueError:
        pass
    print("  ✓ link_to_concept enforces memory→concept direction")


def test_link_to_unknown_raises():
    """Linking with non-existent nodes should raise."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    
    try:
        h.link_to_concept("m", "nonexistent", weight=0.5)
        assert False
    except KeyError:
        pass
    print("  ✓ Linking unknown concept raises KeyError")


def test_connect_concepts_requires_both_concepts():
    """Sideways edges only between concepts, not memories."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    h.add_concept(Belief(name="c1"))
    h.add_concept(Belief(name="c2"))
    
    # Concept-to-concept works
    h.connect_concepts("c1", "c2", weight=0.5)
    
    # Memory-to-concept should fail (use link_to_concept instead)
    try:
        h.connect_concepts("m", "c1", weight=0.5)
        assert False
    except ValueError:
        pass
    print("  ✓ connect_concepts requires both ends to be concepts")


def test_update_memory_propagates_up():
    """A memory update should also update its parent concept."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="event"))
    h.add_concept(Belief(name="abstraction"))
    h.link_to_concept("event", "abstraction", weight=0.8)
    
    h.update_memory("event", evidence_value=42.0, evidence_weight=2.0)
    
    event = h.network.get("event")
    abstraction = h.network.get("abstraction")
    
    # Both should have been updated
    assert event.n_updates == 1
    assert abstraction.n_updates == 1
    
    # Memory got full strength evidence
    assert event.tau >= 2.0  # at least the evidence_weight
    print(f"  ✓ Memory update propagates up: event τ={event.tau:.3f}, "
          f"concept τ={abstraction.tau:.3f}")


def test_aggregation_strength_matches_math():
    """Verify the exact aggregation formula: evidence_weight × edge × factor."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    h.add_concept(Belief(name="c"))
    h.link_to_concept("m", "c", weight=0.8)
    
    h.update_memory("m", evidence_value=10.0, evidence_weight=5.0)
    
    # Memory gets full 5.0 precision (plus EPSILON prior)
    # Concept gets: 5.0 × 0.8 × HIERARCHY_AGGREGATION_FACTOR (= 0.7) = 2.8
    expected_concept_tau = 5.0 * 0.8 * HIERARCHY_AGGREGATION_FACTOR
    
    concept = h.network.get("c")
    # Allow small epsilon from prior
    assert abs(concept.tau - expected_concept_tau) < 0.01, \
        f"Expected concept tau≈{expected_concept_tau}, got {concept.tau}"
    print(f"  ✓ Aggregation math exact: expected τ={expected_concept_tau}, "
          f"got τ={concept.tau:.3f}")


def test_concept_propagates_sideways():
    """Updating one concept should weakly update connected concepts."""
    h = HierarchicalNetwork()
    h.add_concept(Belief(name="c1"))
    h.add_concept(Belief(name="c2"))
    h.connect_concepts("c1", "c2", weight=0.6)
    
    h.update_concept("c1", evidence_value=50.0, evidence_weight=3.0)
    
    c2 = h.network.get("c2")
    assert c2.n_updates == 1
    # c2 got: 3.0 × 0.6 × PROPAGATION_FACTOR (0.2) = 0.36
    expected_c2_tau = 3.0 * 0.6 * PROPAGATION_FACTOR
    assert abs(c2.tau - expected_c2_tau) < 0.01, \
        f"Expected c2 tau≈{expected_c2_tau}, got {c2.tau}"
    print(f"  ✓ Concept→concept propagation exact: τ={c2.tau:.3f}")


def test_concept_does_not_flow_down_to_memory():
    """Updating a concept should NOT touch its child memories."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    h.add_concept(Belief(name="c"))
    h.link_to_concept("m", "c", weight=0.8)
    
    # Update the concept directly
    h.update_concept("c", evidence_value=100.0, evidence_weight=5.0)
    
    m = h.network.get("m")
    # Memory should be untouched
    assert m.n_updates == 0, \
        f"Memory should not be updated, but n_updates={m.n_updates}"
    print(f"  ✓ Concept update does not flow down to memory")


def test_memory_does_not_propagate_sideways():
    """Two memories linked to the same concept should not affect each other."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m1"))
    h.add_memory(Belief(name="m2"))
    h.add_concept(Belief(name="c"))
    h.link_to_concept("m1", "c", weight=0.7)
    h.link_to_concept("m2", "c", weight=0.7)
    
    # Update m1
    h.update_memory("m1", evidence_value=50.0, evidence_weight=2.0)
    
    m2 = h.network.get("m2")
    assert m2.n_updates == 0, \
        f"m2 should not be updated by m1's update, but n_updates={m2.n_updates}"
    print(f"  ✓ Memory→memory propagation blocked")


def test_memories_supporting_concept():
    """Querying concept's supporting memories should list all linked."""
    h = HierarchicalNetwork()
    h.add_concept(Belief(name="c"))
    h.add_memory(Belief(name="m1"))
    h.add_memory(Belief(name="m2"))
    h.add_memory(Belief(name="m3"))
    h.link_to_concept("m1", "c", weight=0.5)
    h.link_to_concept("m2", "c", weight=0.7)
    # m3 is unlinked
    
    supporters = h.memories_supporting("c")
    assert "m1" in supporters
    assert "m2" in supporters
    assert "m3" not in supporters
    print(f"  ✓ memories_supporting: {supporters}")


def test_concept_for_memory():
    """Query a memory's parent concept."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    h.add_concept(Belief(name="c"))
    h.link_to_concept("m", "c", weight=0.6)
    
    assert h.concept_for("m") == "c"
    
    # Unlinked memory
    h.add_memory(Belief(name="orphan"))
    assert h.concept_for("orphan") is None
    print(f"  ✓ concept_for returns parent or None")


def test_update_memory_on_non_memory_raises():
    """Calling update_memory on a concept node should fail."""
    h = HierarchicalNetwork()
    h.add_concept(Belief(name="c"))
    try:
        h.update_memory("c", evidence_value=10.0, evidence_weight=1.0)
        assert False
    except ValueError:
        pass
    print("  ✓ update_memory on concept raises")


def test_update_concept_on_non_concept_raises():
    """Calling update_concept on a memory node should fail."""
    h = HierarchicalNetwork()
    h.add_memory(Belief(name="m"))
    try:
        h.update_concept("m", evidence_value=10.0, evidence_weight=1.0)
        assert False
    except ValueError:
        pass
    print("  ✓ update_concept on memory raises")


def test_full_scenario():
    """End-to-end: multiple memories build up a concept."""
    h = HierarchicalNetwork()
    h.add_concept(Belief(name="user_age_concept"))
    
    # Five memories, each contributing evidence about age
    ages_observed = [29.5, 30.0, 30.2, 29.8, 30.1]
    for i, age in enumerate(ages_observed):
        m = Belief(name=f"obs_{i}")
        h.add_memory(m)
        h.link_to_concept(f"obs_{i}", "user_age_concept", weight=0.8)
        h.update_memory(f"obs_{i}", evidence_value=age, evidence_weight=1.0)
    
    concept = h.network.get("user_age_concept")
    assert concept.n_updates == 5
    # Mean should be near 30 (close to true mean of 29.92)
    assert 29.5 < concept.mu < 30.5, f"Concept μ={concept.mu} unexpected"
    print(f"  ✓ Full scenario: 5 memories → concept μ={concept.mu:.3f}, "
          f"n={concept.n_updates}, confidence={concept.confidence():.3f}")


def run_all_tests():
    tests = [
        test_empty_hierarchy,
        test_add_memory_and_concept,
        test_link_to_concept_requires_correct_levels,
        test_link_to_unknown_raises,
        test_connect_concepts_requires_both_concepts,
        test_update_memory_propagates_up,
        test_aggregation_strength_matches_math,
        test_concept_propagates_sideways,
        test_concept_does_not_flow_down_to_memory,
        test_memory_does_not_propagate_sideways,
        test_memories_supporting_concept,
        test_concept_for_memory,
        test_update_memory_on_non_memory_raises,
        test_update_concept_on_non_concept_raises,
        test_full_scenario,
    ]
    
    print("=" * 70)
    print("HIERARCHICAL NETWORK TESTS")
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
