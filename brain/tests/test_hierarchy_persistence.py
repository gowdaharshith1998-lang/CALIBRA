"""
Tests for HierarchicalNetwork persistence.

Verifies:
  1. Empty hierarchy round-trip
  2. Hierarchy with memory + concept round-trips with levels preserved
  3. Parent edges preserved with exact weights
  4. Sideways concept-concept edges preserved
  5. Saved file has version 2
  6. Saved file contains levels and parents fields
  7. Loaded hierarchy is functionally identical (same updates → same results)
  8. v1 file (flat network) loads as empty-level hierarchy (backward compat)
  9. Future version raises
  10. Malformed level value raises
  11. Parent edge to unknown belief raises
  12. Mixed memory + concept beliefs of both types round-trip
  13. Atomic write cleanup
"""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork
from brain.memory.persistence import (
    FORMAT_VERSION,
    HIERARCHY_FORMAT_VERSION,
    hierarchy_summary,
    load,
    load_hierarchy,
    save,
    save_hierarchy,
)


def _tmpfile():
    fd, path = tempfile.mkstemp(suffix=".json", prefix="brain_test_")
    os.close(fd)
    os.unlink(path)
    return Path(path)


def test_empty_hierarchy_round_trip():
    """An empty hierarchy should save and load as empty."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        save_hierarchy(h, path)
        loaded = load_hierarchy(path)

        s = loaded.size()
        assert s["memories"] == 0
        assert s["concepts"] == 0
        assert s["parent_edges"] == 0
        print("  ✓ Empty hierarchy round-trips")
    finally:
        path.unlink(missing_ok=True)


def test_levels_preserved():
    """Memory/concept levels should round-trip correctly."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        h.add_memory(Belief(name="m1"))
        h.add_memory(Belief(name="m2"))
        h.add_concept(Belief(name="c1"))

        save_hierarchy(h, path)
        loaded = load_hierarchy(path)

        assert loaded.level_of("m1") == "memory"
        assert loaded.level_of("m2") == "memory"
        assert loaded.level_of("c1") == "concept"
        print("  ✓ Levels preserved across save/load")
    finally:
        path.unlink(missing_ok=True)


def test_parent_edges_preserved():
    """Parent edges with weights should round-trip exactly."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        h.add_memory(Belief(name="m1"))
        h.add_memory(Belief(name="m2"))
        h.add_concept(Belief(name="c"))
        h.link_to_concept("m1", "c", weight=0.7)
        h.link_to_concept("m2", "c", weight=0.3)

        save_hierarchy(h, path)
        loaded = load_hierarchy(path)

        assert loaded.concept_for("m1") == "c"
        assert loaded.concept_for("m2") == "c"
        # Check weights via internal parents dict
        assert loaded.parents["m1"] == ("c", 0.7)
        assert loaded.parents["m2"] == ("c", 0.3)
        print(f"  ✓ Parent edges preserved: {loaded.parents}")
    finally:
        path.unlink(missing_ok=True)


def test_sideways_edges_preserved():
    """Concept-concept edges should round-trip."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        h.add_concept(Belief(name="c1"))
        h.add_concept(Belief(name="c2"))
        h.add_concept(Belief(name="c3"))
        h.connect_concepts("c1", "c2", weight=0.6)
        h.connect_concepts("c2", "c3", weight=0.4)

        save_hierarchy(h, path)
        loaded = load_hierarchy(path)

        assert loaded.network.edge_weight("c1", "c2") == 0.6
        assert loaded.network.edge_weight("c2", "c3") == 0.4
        assert loaded.network.edge_weight("c1", "c3") == 0.0  # not connected
        print("  ✓ Sideways edges preserved")
    finally:
        path.unlink(missing_ok=True)


def test_saved_file_has_version_2():
    """Saved hierarchy should declare version 2."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        h.add_concept(Belief(name="c"))
        save_hierarchy(h, path)

        with open(path) as f:
            data = json.load(f)

        assert data["version"] == HIERARCHY_FORMAT_VERSION
        assert HIERARCHY_FORMAT_VERSION == 2
        print(f"  ✓ Version field = {data['version']}")
    finally:
        path.unlink(missing_ok=True)


def test_saved_file_contains_hierarchy_fields():
    """Saved file should have 'levels' and 'parents' keys."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        h.add_memory(Belief(name="m"))
        h.add_concept(Belief(name="c"))
        h.link_to_concept("m", "c", weight=0.5)
        save_hierarchy(h, path)

        with open(path) as f:
            data = json.load(f)

        assert "levels" in data
        assert "parents" in data
        assert data["levels"]["m"] == "memory"
        assert data["levels"]["c"] == "concept"
        assert data["parents"]["m"] == ["c", 0.5]
        print("  ✓ Hierarchy fields present in saved JSON")
    finally:
        path.unlink(missing_ok=True)


def test_loaded_hierarchy_is_functional():
    """Loaded hierarchy should behave bit-identically on subsequent updates."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        h.add_memory(Belief(name="m"))
        h.add_concept(Belief(name="c"))
        h.link_to_concept("m", "c", weight=0.8)

        # Pre-save updates
        h.update_memory("m", evidence_value=10.0, evidence_weight=2.0)

        save_hierarchy(h, path)
        loaded = load_hierarchy(path)

        # Apply identical update to both
        h.update_memory("m", evidence_value=20.0, evidence_weight=3.0)
        loaded.update_memory("m", evidence_value=20.0, evidence_weight=3.0)

        # Compare both memory and concept state
        m_orig = h.network.get("m")
        m_load = loaded.network.get("m")
        c_orig = h.network.get("c")
        c_load = loaded.network.get("c")

        assert m_orig.mu == m_load.mu, f"mu drift: {m_orig.mu} vs {m_load.mu}"
        assert m_orig.tau == m_load.tau
        assert c_orig.mu == c_load.mu
        assert c_orig.tau == c_load.tau
        print("  ✓ Loaded hierarchy bit-identical after updates")
    finally:
        path.unlink(missing_ok=True)


def test_v1_file_loads_as_empty_level_hierarchy():
    """A v1 (flat BeliefNetwork) file should load via load_hierarchy with no levels."""
    path = _tmpfile()
    try:
        # Save a flat network using the v1 save() function
        net = BeliefNetwork()
        net.add_belief(Belief(name="x"))
        net.add_belief(Belief(name="y"))
        net.connect("x", "y", weight=0.5)
        save(net, path)

        # Now load it via the hierarchy loader
        loaded = load_hierarchy(path)

        # All beliefs should be there
        assert loaded.network.has("x")
        assert loaded.network.has("y")
        assert loaded.network.edge_weight("x", "y") == 0.5
        # But no levels assigned
        assert loaded.level_of("x") is None
        assert loaded.level_of("y") is None
        # No parent edges either
        assert len(loaded.parents) == 0
        print("  ✓ v1 file loads as flat hierarchy (backward compat)")
    finally:
        path.unlink(missing_ok=True)


def test_future_version_raises():
    """A file from a newer format should refuse to load."""
    path = _tmpfile()
    try:
        future_data = {
            "version": HIERARCHY_FORMAT_VERSION + 99,
            "saved_at": 0,
            "n_propagations": 0,
            "beliefs": [],
            "edges": [],
            "levels": {},
            "parents": {},
        }
        with open(path, "w") as f:
            json.dump(future_data, f)

        try:
            load_hierarchy(path)
            assert False, "Should have raised"
        except ValueError as e:
            assert "newer format" in str(e)
        print("  ✓ Future version raises ValueError")
    finally:
        path.unlink(missing_ok=True)


def test_malformed_level_raises():
    """An invalid level value should refuse to load."""
    path = _tmpfile()
    try:
        bad_data = {
            "version": HIERARCHY_FORMAT_VERSION,
            "saved_at": 0,
            "n_propagations": 0,
            "beliefs": [
                {
                    "type": "Belief",
                    "name": "x",
                    "mu": 0.0,
                    "tau": 1e-9,
                    "last_update": 0,
                    "n_updates": 0,
                }
            ],
            "edges": [],
            "levels": {"x": "not_a_real_level"},
            "parents": {},
        }
        with open(path, "w") as f:
            json.dump(bad_data, f)

        try:
            load_hierarchy(path)
            assert False
        except ValueError as e:
            assert "Invalid level" in str(e)
        print("  ✓ Malformed level raises ValueError")
    finally:
        path.unlink(missing_ok=True)


def test_parent_edge_to_unknown_raises():
    """Parent edge referencing a non-existent belief should refuse to load."""
    path = _tmpfile()
    try:
        bad_data = {
            "version": HIERARCHY_FORMAT_VERSION,
            "saved_at": 0,
            "n_propagations": 0,
            "beliefs": [
                {
                    "type": "Belief",
                    "name": "m",
                    "mu": 0.0,
                    "tau": 1e-9,
                    "last_update": 0,
                    "n_updates": 0,
                }
            ],
            "edges": [],
            "levels": {"m": "memory"},
            "parents": {"m": ["nonexistent_concept", 0.5]},
        }
        with open(path, "w") as f:
            json.dump(bad_data, f)

        try:
            load_hierarchy(path)
            assert False
        except ValueError as e:
            assert "unknown concept" in str(e).lower()
        print("  ✓ Parent edge to unknown raises ValueError")
    finally:
        path.unlink(missing_ok=True)


def test_mixed_belief_types_round_trip():
    """A hierarchy with both Belief and CategoricalBelief should round-trip."""
    path = _tmpfile()
    try:
        h = HierarchicalNetwork()
        # Memories of different types
        h.add_memory(Belief(name="age_obs"))
        h.add_memory(CategoricalBelief(name="name_obs"))
        # Concepts of different types
        h.add_concept(Belief(name="age_concept"))
        h.add_concept(CategoricalBelief(name="name_concept"))

        h.link_to_concept("age_obs", "age_concept", weight=0.9)
        h.link_to_concept("name_obs", "name_concept", weight=0.9)
        h.connect_concepts("age_concept", "name_concept", weight=0.3)

        # Apply updates so beliefs have content
        h.update_memory("age_obs", evidence_value=30.0, evidence_weight=2.0)
        h.update_memory("name_obs", evidence_value="Hg", evidence_weight=5.0)

        save_hierarchy(h, path)
        loaded = load_hierarchy(path)

        # Verify types preserved
        assert isinstance(loaded.network.get("age_obs"), Belief)
        assert isinstance(loaded.network.get("name_obs"), CategoricalBelief)
        assert isinstance(loaded.network.get("age_concept"), Belief)
        assert isinstance(loaded.network.get("name_concept"), CategoricalBelief)

        # Verify levels preserved
        assert loaded.level_of("age_obs") == "memory"
        assert loaded.level_of("name_concept") == "concept"

        # Verify content preserved
        assert loaded.network.get("name_obs").alphas["Hg"] == 6.0  # 1.0 prior + 5.0

        print(f"  ✓ Mixed belief types round-trip: {hierarchy_summary(loaded)}")
    finally:
        path.unlink(missing_ok=True)


def test_atomic_write_cleanup():
    """No .tmp file should remain after successful save."""
    path = _tmpfile()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        h = HierarchicalNetwork()
        h.add_concept(Belief(name="c"))
        save_hierarchy(h, path)

        assert path.exists()
        assert not tmp_path.exists(), f"Leftover tmp: {tmp_path}"
        print("  ✓ Atomic write cleanup correct")
    finally:
        path.unlink(missing_ok=True)
        tmp_path.unlink(missing_ok=True)


def run_all_tests():
    tests = [
        test_empty_hierarchy_round_trip,
        test_levels_preserved,
        test_parent_edges_preserved,
        test_sideways_edges_preserved,
        test_saved_file_has_version_2,
        test_saved_file_contains_hierarchy_fields,
        test_loaded_hierarchy_is_functional,
        test_v1_file_loads_as_empty_level_hierarchy,
        test_future_version_raises,
        test_malformed_level_raises,
        test_parent_edge_to_unknown_raises,
        test_mixed_belief_types_round_trip,
        test_atomic_write_cleanup,
    ]

    print("=" * 70)
    print("HIERARCHY PERSISTENCE TESTS")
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
