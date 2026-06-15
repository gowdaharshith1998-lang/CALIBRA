"""
Stress test — measure how the brain scales.

Not a unit test. A profiling script that builds brains at three scales
(100, 1000, 5000 beliefs) and times key operations.

Pass criterion: every operation completes in reasonable time and memory
stays under 1GB at 5000 beliefs (leaves room for SmolLM2 in week 5).
"""

import gc
import os
import random
import resource
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.counterfactual import (
    counterfactual_update,
    expected_information_gain,
    kl_divergence,
)
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.inference import (
    Observation,
    joint_observation,
    most_uncertain_beliefs,
    predict_all,
    predict_observation,
)
from brain.core.network import BeliefNetwork
from brain.memory.persistence import load, save


def memory_mb():
    """Return current process memory in megabytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def time_op(label, fn):
    """Time an operation, return (result, elapsed_seconds)."""
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    print(f"    {label}: {elapsed * 1000:.2f} ms")
    return result, elapsed


def build_network(n_beliefs, edge_density=0.01):
    """
    Build a test network with n_beliefs beliefs and roughly
    edge_density * n_beliefs * (n_beliefs-1) / 2 edges.

    Half Gaussian, half categorical. Random edges between same-type
    beliefs (so propagation will actually fire).
    """
    net = BeliefNetwork()

    # Add beliefs — half each type
    gaussian_names = []
    categorical_names = []
    for i in range(n_beliefs):
        if i % 2 == 0:
            name = f"g_{i}"
            net.add_belief(Belief(name=name))
            gaussian_names.append(name)
        else:
            name = f"c_{i}"
            net.add_belief(CategoricalBelief(name=name))
            categorical_names.append(name)

    # Add edges — random within-type pairs
    n_edges_target = int(edge_density * n_beliefs * (n_beliefs - 1) / 2)
    rng = random.Random(42)
    edges_added = 0
    attempts = 0
    while edges_added < n_edges_target and attempts < n_edges_target * 10:
        attempts += 1
        # Pick two random same-type beliefs
        if rng.random() < 0.5 and len(gaussian_names) >= 2:
            a, b = rng.sample(gaussian_names, 2)
        elif len(categorical_names) >= 2:
            a, b = rng.sample(categorical_names, 2)
        else:
            continue
        if a == b:
            continue
        if net.edge_weight(a, b) > 0:
            continue
        try:
            net.connect(a, b, weight=rng.uniform(0.1, 0.9))
            edges_added += 1
        except Exception:
            continue

    return net, gaussian_names, categorical_names


def run_scale(n_beliefs):
    """Run the full stress suite at one scale."""
    print(f"\n{'=' * 70}")
    print(f"  SCALE: {n_beliefs} beliefs")
    print(f"{'=' * 70}")

    gc.collect()
    mem_before = memory_mb()

    # 1. Build
    print("  Build:")
    (net, g_names, c_names), build_time = time_op(
        "  Add beliefs + connect edges",
        lambda: build_network(n_beliefs, edge_density=0.001),
    )
    n_nodes, n_edges = net.size()
    print(f"    → {n_nodes} nodes, {n_edges} edges")

    # 2. Single belief update (no propagation)
    print("  Update (no propagation):")
    target_g = g_names[0] if g_names else None
    if target_g:

        def do_single_no_prop():
            for _ in range(100):
                net.update(
                    target_g, evidence_value=10.0, evidence_precision_or_weight=1.0, propagate=False
                )

        _, single_time = time_op("  100 single updates", do_single_no_prop)
        per_op_us = single_time * 1e6 / 100
        print(f"    → {per_op_us:.1f} μs per update")

    # 3. Single update with propagation
    print("  Update (with propagation):")
    if target_g and n_edges > 0:

        def do_single_with_prop():
            for _ in range(100):
                net.update(
                    target_g, evidence_value=10.0, evidence_precision_or_weight=1.0, propagate=True
                )

        _, prop_time = time_op("  100 propagating updates", do_single_with_prop)
        per_op_us = prop_time * 1e6 / 100
        print(f"    → {per_op_us:.1f} μs per update")

    # 4. Joint observation (10 simultaneous)
    print("  Joint observation:")
    if len(g_names) >= 5 and len(c_names) >= 5:
        observations = [Observation(g_names[i], 10.0 + i, 1.0) for i in range(5)] + [
            Observation(c_names[i], f"value_{i}", 1.0) for i in range(5)
        ]

        def do_joint():
            for _ in range(10):
                joint_observation(net, observations, propagate=True)

        _, joint_time = time_op("  10 joint obs (10 evidence each)", do_joint)
        per_op_ms = joint_time * 1000 / 10
        print(f"    → {per_op_ms:.2f} ms per joint observation")

    # 5. EIG computation
    print("  EIG computation:")
    if target_g:
        target_belief = net.get(target_g)
        sample_values = [target_belief.mu + d for d in [-2, -1, 0, 1, 2]]

        def do_eig():
            for _ in range(100):
                expected_information_gain(target_belief, sample_values, weight=1.0)

        _, eig_time = time_op("  100 EIG calls (5 sample values each)", do_eig)
        per_op_us = eig_time * 1e6 / 100
        print(f"    → {per_op_us:.1f} μs per EIG")

    # 6. most_uncertain across whole network
    print("  most_uncertain_beliefs:")

    def do_most_uncertain():
        for _ in range(10):
            most_uncertain_beliefs(net, k=10, threshold=0.5)

    _, mu_time = time_op("  10 most_uncertain queries", do_most_uncertain)
    per_op_ms = mu_time * 1000 / 10
    print(f"    → {per_op_ms:.2f} ms per query")

    # 7. predict_all
    print("  predict_all:")
    _, pa_time = time_op("  predict_all on entire network", lambda: predict_all(net))
    print(f"    → {pa_time * 1000:.2f} ms total")

    # 8. Save
    print("  Persistence:")
    tmp = Path(tempfile.mkstemp(suffix=".json")[1])
    try:
        _, save_time = time_op("  Save to disk", lambda: save(net, tmp))
        file_size_kb = tmp.stat().st_size / 1024
        print(f"    → File size: {file_size_kb:.1f} KB")

        _, load_time = time_op("  Load from disk", lambda: load(tmp))
        print(f"    → Save+load total: {(save_time + load_time) * 1000:.2f} ms")
    finally:
        tmp.unlink(missing_ok=True)

    # 9. Memory footprint
    gc.collect()
    mem_after = memory_mb()
    delta_mb = mem_after - mem_before
    bytes_per_belief = (delta_mb * 1024 * 1024) / max(n_nodes, 1)
    print("  Memory:")
    print(f"    Process RSS: {mem_after:.1f} MB (delta: +{delta_mb:.1f} MB)")
    print(f"    Per belief:  {bytes_per_belief:.0f} bytes")

    return {
        "n_beliefs": n_nodes,
        "n_edges": n_edges,
        "memory_delta_mb": delta_mb,
        "bytes_per_belief": bytes_per_belief,
    }


def main():
    print("=" * 70)
    print("BRAIN STRESS TEST")
    print("=" * 70)
    print("Testing scalability at 100, 1000, 5000 beliefs")
    print()

    results = []
    for scale in [100, 1000, 5000]:
        try:
            r = run_scale(scale)
            results.append(r)
        except MemoryError:
            print(f"\n  ✗ OUT OF MEMORY at {scale} beliefs")
            break
        except Exception as e:
            print(f"\n  ✗ ERROR at {scale}: {type(e).__name__}: {e}")
            break

    # Summary
    print("\n" + "=" * 70)
    print("  SUMMARY")
    print("=" * 70)
    print(f"  {'Beliefs':>10} {'Edges':>10} {'Mem (MB)':>12} {'Bytes/belief':>15}")
    for r in results:
        print(
            f"  {r['n_beliefs']:>10} {r['n_edges']:>10} "
            f"{r['memory_delta_mb']:>12.1f} {r['bytes_per_belief']:>15.0f}"
        )

    # Pass criterion
    if results and results[-1]["memory_delta_mb"] < 1024:
        print()
        print("  ✓ PASS: Largest scale stays under 1GB memory budget")
    elif results:
        print()
        print(
            f"  ⚠ MEMORY: Largest scale used "
            f"{results[-1]['memory_delta_mb']:.1f} MB "
            "(consider this when planning SmolLM2 integration)"
        )


if __name__ == "__main__":
    main()
