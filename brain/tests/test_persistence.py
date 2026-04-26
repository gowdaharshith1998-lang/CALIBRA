"""
Tests for persistence (save/load BeliefNetwork to disk).

Verifies:
  1. Empty network round-trip
  2. Single Belief round-trip preserves all fields
  3. Single CategoricalBelief round-trip preserves all alphas
  4. Network with edges round-trips correctly
  5. Mixed continuous + categorical network round-trips
  6. Saved file is valid JSON
  7. Saved file has version field
  8. Loading nonexistent file raises
  9. Loading file from future version raises
  10. Loading malformed file raises
  11. Loaded network is functionally identical (updates produce same results)
  12. Atomic write: tmp file is gone after successful save
  13. save_summary returns correct counts
"""

import sys
import os
import json
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.memory.persistence import save, load, save_summary, FORMAT_VERSION


def _tmpfile():
    """Get a temporary file path for testing."""
    fd, path = tempfile.mkstemp(suffix=".json", prefix="brain_test_")
    os.close(fd)
    os.unlink(path)  # we want the path, not the file
    return Path(path)


def test_empty_network_round_trip():
    """An empty network should save and load as empty."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        save(net, path)
        loaded = load(path)
        
        n_nodes, n_edges = loaded.size()
        assert n_nodes == 0
        assert n_edges == 0
        assert loaded.n_propagations == 0
        print("  ✓ Empty network round-trips")
    finally:
        path.unlink(missing_ok=True)


def test_single_belief_round_trip():
    """A Belief with all fields populated should round-trip exactly."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        b = Belief(name="user_age")
        net.add_belief(b)
        # Apply some updates so all fields have non-default values
        for _ in range(20):
            net.update("user_age", evidence_value=30.0,
                       evidence_precision_or_weight=1.0, propagate=False)
        
        original_mu = b.mu
        original_tau = b.tau
        original_n = b.n_updates
        original_last = b.last_update
        
        save(net, path)
        loaded = load(path)
        
        recovered = loaded.get("user_age")
        assert recovered is not None
        assert recovered.name == "user_age"
        assert recovered.mu == original_mu, f"mu drifted: {original_mu} -> {recovered.mu}"
        assert recovered.tau == original_tau, f"tau drifted: {original_tau} -> {recovered.tau}"
        assert recovered.n_updates == original_n
        assert recovered.last_update == original_last
        print(f"  ✓ Belief round-trip exact: μ={recovered.mu:.6f}, τ={recovered.tau:.6f}")
    finally:
        path.unlink(missing_ok=True)


def test_categorical_belief_round_trip():
    """A CategoricalBelief should preserve all category alphas."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        cb = CategoricalBelief(name="favorite_lang")
        net.add_belief(cb)
        net.update("favorite_lang", evidence_value="Python",
                   evidence_precision_or_weight=10.0, propagate=False)
        net.update("favorite_lang", evidence_value="Rust",
                   evidence_precision_or_weight=5.0, propagate=False)
        net.update("favorite_lang", evidence_value="JavaScript",
                   evidence_precision_or_weight=2.0, propagate=False)
        
        original_alphas = dict(cb.alphas)
        original_n = cb.n_updates
        
        save(net, path)
        loaded = load(path)
        
        recovered = loaded.get("favorite_lang")
        assert recovered is not None
        assert isinstance(recovered, CategoricalBelief)
        assert recovered.alphas == original_alphas, \
            f"alphas drifted: {original_alphas} -> {recovered.alphas}"
        assert recovered.n_updates == original_n
        print(f"  ✓ CategoricalBelief round-trip exact: {recovered.alphas}")
    finally:
        path.unlink(missing_ok=True)


def test_edges_round_trip():
    """Edges with their weights should round-trip exactly."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        net.add_belief(Belief(name="a"))
        net.add_belief(Belief(name="b"))
        net.add_belief(Belief(name="c"))
        net.connect("a", "b", weight=0.7)
        net.connect("b", "c", weight=0.3)
        net.connect("a", "c", weight=0.1)
        
        save(net, path)
        loaded = load(path)
        
        # All three edges should be present with correct weights
        assert loaded.edge_weight("a", "b") == 0.7
        assert loaded.edge_weight("b", "a") == 0.7  # symmetric
        assert loaded.edge_weight("b", "c") == 0.3
        assert loaded.edge_weight("a", "c") == 0.1
        
        n_nodes, n_edges = loaded.size()
        assert n_nodes == 3
        assert n_edges == 3
        print(f"  ✓ All 3 edges preserved with correct weights")
    finally:
        path.unlink(missing_ok=True)


def test_mixed_network_round_trip():
    """A network with both belief types should round-trip."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        net.add_belief(Belief(name="age"))
        net.add_belief(CategoricalBelief(name="name"))
        net.add_belief(CategoricalBelief(name="lang"))
        net.connect("name", "lang", weight=0.5)
        net.connect("age", "name", weight=0.2)
        
        net.update("age", evidence_value=30.0, evidence_precision_or_weight=2.0,
                   propagate=False)
        net.update("name", evidence_value="Hg", evidence_precision_or_weight=5.0,
                   propagate=False)
        net.update("lang", evidence_value="Python",
                   evidence_precision_or_weight=8.0, propagate=False)
        
        save(net, path)
        loaded = load(path)
        
        # Verify types preserved
        assert isinstance(loaded.get("age"), Belief)
        assert isinstance(loaded.get("name"), CategoricalBelief)
        assert isinstance(loaded.get("lang"), CategoricalBelief)
        
        # Verify content
        # Note: alphas[X] = prior (1.0) + evidence_weight, so:
        #   "Hg" with weight 5.0 -> alpha = 6.0
        #   "Python" with weight 8.0 -> alpha = 9.0
        assert loaded.get("name").alphas["Hg"] == 6.0, \
            f"Expected Hg alpha=6.0, got {loaded.get('name').alphas['Hg']}"
        assert loaded.get("lang").alphas["Python"] == 9.0, \
            f"Expected Python alpha=9.0, got {loaded.get('lang').alphas['Python']}"
        
        # Verify edges
        assert loaded.edge_weight("name", "lang") == 0.5
        assert loaded.edge_weight("age", "name") == 0.2
        print(f"  ✓ Mixed network round-trip: {repr(loaded)}")
    finally:
        path.unlink(missing_ok=True)


def test_saved_file_is_valid_json():
    """The saved file must be parseable JSON."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        net.add_belief(Belief(name="x"))
        save(net, path)
        
        # Should be able to load with stdlib json
        with open(path) as f:
            data = json.load(f)
        
        assert "version" in data
        assert "beliefs" in data
        assert "edges" in data
        print("  ✓ Saved file is valid JSON")
    finally:
        path.unlink(missing_ok=True)


def test_saved_file_has_version():
    """Saved file should include format version."""
    path = _tmpfile()
    try:
        net = BeliefNetwork()
        save(net, path)
        
        with open(path) as f:
            data = json.load(f)
        
        assert data["version"] == FORMAT_VERSION
        print(f"  ✓ Saved file version = {data['version']}")
    finally:
        path.unlink(missing_ok=True)


def test_load_nonexistent_raises():
    """Loading a missing file should raise FileNotFoundError."""
    bogus = Path("/tmp/this_file_definitely_does_not_exist_12345.json")
    bogus.unlink(missing_ok=True)
    
    try:
        load(bogus)
        assert False, "Should have raised"
    except FileNotFoundError:
        pass
    print("  ✓ Missing file raises FileNotFoundError")


def test_load_future_version_raises():
    """Loading a file from a newer format version should raise."""
    path = _tmpfile()
    try:
        # Manually write a file claiming a future version
        future_data = {
            "version": FORMAT_VERSION + 99,
            "saved_at": 0,
            "n_propagations": 0,
            "beliefs": [],
            "edges": [],
        }
        with open(path, "w") as f:
            json.dump(future_data, f)
        
        try:
            load(path)
            assert False, "Should have raised"
        except ValueError as e:
            assert "newer format" in str(e)
        print("  ✓ Future version raises ValueError")
    finally:
        path.unlink(missing_ok=True)


def test_load_malformed_raises():
    """Loading a file with no version field should raise."""
    path = _tmpfile()
    try:
        with open(path, "w") as f:
            json.dump({"beliefs": [], "edges": []}, f)
        
        try:
            load(path)
            assert False, "Should have raised"
        except ValueError:
            pass
        print("  ✓ Malformed file raises ValueError")
    finally:
        path.unlink(missing_ok=True)


def test_loaded_network_is_functional():
    """A loaded network should behave identically to the original on new updates."""
    path = _tmpfile()
    try:
        # Build and save
        net = BeliefNetwork()
        net.add_belief(Belief(name="x"))
        net.add_belief(Belief(name="y"))
        net.connect("x", "y", weight=0.7)
        for _ in range(10):
            net.update("x", evidence_value=50.0,
                       evidence_precision_or_weight=1.0, propagate=False)
        
        save(net, path)
        
        # Apply same update to BOTH original and loaded — results should match
        loaded = load(path)
        
        s1 = net.update("y", evidence_value=20.0,
                        evidence_precision_or_weight=2.0, propagate=True)
        s2 = loaded.update("y", evidence_value=20.0,
                           evidence_precision_or_weight=2.0, propagate=True)
        
        # Both should have updated y (and propagated to x) identically
        assert net.get("y").mu == loaded.get("y").mu
        assert net.get("y").tau == loaded.get("y").tau
        assert net.get("x").mu == loaded.get("x").mu
        assert net.get("x").tau == loaded.get("x").tau
        print(f"  ✓ Loaded network behaves identically to original")
    finally:
        path.unlink(missing_ok=True)


def test_atomic_write_no_tmp_left_behind():
    """After a successful save, no .tmp file should remain."""
    path = _tmpfile()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        net = BeliefNetwork()
        net.add_belief(Belief(name="x"))
        save(net, path)
        
        assert path.exists()
        assert not tmp_path.exists(), f"Leftover tmp file: {tmp_path}"
        print("  ✓ Atomic write cleanup correct")
    finally:
        path.unlink(missing_ok=True)
        tmp_path.unlink(missing_ok=True)


def test_save_summary_returns_counts():
    """save_summary should return correct shape info."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="a"))
    net.add_belief(Belief(name="b"))
    net.add_belief(CategoricalBelief(name="c"))
    net.connect("a", "b", weight=0.5)
    
    summary = save_summary(net)
    assert summary["beliefs"] == 3
    assert summary["continuous"] == 2
    assert summary["categorical"] == 1
    assert summary["edges"] == 1
    print(f"  ✓ save_summary correct: {summary}")


def run_all_tests():
    tests = [
        test_empty_network_round_trip,
        test_single_belief_round_trip,
        test_categorical_belief_round_trip,
        test_edges_round_trip,
        test_mixed_network_round_trip,
        test_saved_file_is_valid_json,
        test_saved_file_has_version,
        test_load_nonexistent_raises,
        test_load_future_version_raises,
        test_load_malformed_raises,
        test_loaded_network_is_functional,
        test_atomic_write_no_tmp_left_behind,
        test_save_summary_returns_counts,
    ]
    
    print("=" * 70)
    print("PERSISTENCE TESTS")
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
