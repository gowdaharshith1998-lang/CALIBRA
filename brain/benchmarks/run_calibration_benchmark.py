"""
Stage 5b — benchmark runner for the calibrated_query API.

Loads brain/benchmarks/calibration_v1.json, runs each case against the
current calibration thresholds, and reports:
  - per-case actual vs expected state
  - aggregate accuracy
  - confusion matrix
  - weighted error score (3x hallucination + 1x caution + 1x other)

The weighted error is the metric Stage 5c's grid search will minimize.

Usage:
    python brain/benchmarks/run_calibration_benchmark.py
    python brain/benchmarks/run_calibration_benchmark.py --verbose
"""

import argparse
import json
import sys
from pathlib import Path

# Make the brain package importable when running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.calibration import (
    KnowledgeState,
    calibrated_query,
    calibrated_query_network,
)


# ─────────────────────────────────────────────────────────────────
# Network construction from JSON recipe
# ─────────────────────────────────────────────────────────────────

def build_belief(recipe):
    """Construct a Belief or CategoricalBelief from a recipe dict."""
    if recipe["kind"] == "gaussian":
        b = Belief(
            name=recipe["name"],
            prior_mu=recipe["prior_mu"],
            prior_tau=recipe["prior_tau"],
        )
        for upd in recipe["updates"]:
            b.update(
                evidence_value=upd["value"],
                evidence_precision=upd["precision"],
            )
        return b
    elif recipe["kind"] == "categorical":
        b = CategoricalBelief(
            name=recipe["name"],
            alphas=dict(recipe["alphas"]),
        )
        for obs in recipe["updates"]:
            b.update(obs)
        return b
    else:
        raise ValueError(f"Unknown belief kind: {recipe['kind']}")


def build_network(case):
    """Construct the network described by a case."""
    if case["network_kind"] == "flat":
        net = BeliefNetwork()
        for recipe in case["beliefs"]:
            net.add_belief(build_belief(recipe))
        return net
    elif case["network_kind"] == "hierarchical":
        h = HierarchicalNetwork()
        for recipe in case["beliefs"]:
            b = build_belief(recipe)
            layer = case["layer_assignments"].get(b.name, "memory")
            if layer == "memory":
                h.add_memory(b)
            elif layer == "concept":
                h.add_concept(b)
            else:
                raise ValueError(f"Unknown layer: {layer}")
        return h
    else:
        raise ValueError(f"Unknown network_kind: {case['network_kind']}")


# ─────────────────────────────────────────────────────────────────
# Query dispatch
# ─────────────────────────────────────────────────────────────────

def run_query(network, query):
    """Dispatch single-belief vs network-rollup query."""
    if "belief_name" in query:
        # Single-belief query
        return calibrated_query(
            network,
            query["belief_name"],
            value=query.get("value"),
        )
    else:
        # Network rollup query
        return calibrated_query_network(
            network,
            prefix=query.get("prefix"),
            belief_names=query.get("belief_names"),
            layer=query.get("layer"),
        )


# ─────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────

# Weighted error matrix: rows=actual, cols=expected
# Penalty for confidently wrong (hallucination) is highest.
ERROR_WEIGHTS = {
    # (actual, expected) -> penalty
    ("KNOW", "KNOW"): 0,
    ("KNOW", "UNCERTAIN"): 3,    # claimed certainty when should hedge — hallucination-class
    ("KNOW", "UNKNOWN"): 3,      # claimed certainty when should abstain — pure hallucination
    ("UNCERTAIN", "KNOW"): 1,    # excessive caution
    ("UNCERTAIN", "UNCERTAIN"): 0,
    ("UNCERTAIN", "UNKNOWN"): 1, # claimed partial knowledge when none — minor caution issue
    ("UNKNOWN", "KNOW"): 1,      # excessive caution
    ("UNKNOWN", "UNCERTAIN"): 1, # excessive caution
    ("UNKNOWN", "UNKNOWN"): 0,
}


def score_result(actual_state, expected_state, expected_extras, result):
    """Score one case. Returns (correct, penalty, mismatch_reason)."""
    state_match = actual_state == expected_state
    penalty = ERROR_WEIGHTS[(actual_state, expected_state)]

    # For network-rollup cases, also check n_beliefs_matched if specified
    if "n_beliefs_matched" in expected_extras:
        expected_n = expected_extras["n_beliefs_matched"]
        actual_n = getattr(result, "n_beliefs_matched", None)
        if actual_n != expected_n:
            return (False, penalty + 1, f"n_beliefs_matched: expected {expected_n}, got {actual_n}")

    if state_match:
        return (True, 0, None)
    return (False, penalty, f"state: expected {expected_state}, got {actual_state}")


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument(
        "--fixture",
        default=str(Path(__file__).parent / "calibration_v1.json"),
    )
    args = parser.parse_args()

    with open(args.fixture) as f:
        data = json.load(f)

    cases = data["cases"]
    n_correct = 0
    total_penalty = 0
    confusion = {}  # (expected, actual) -> count
    failures = []

    for case in cases:
        net = build_network(case)
        result = run_query(net, case["query"])
        actual = result.state.value
        expected = case["expected"]["state"]

        confusion[(expected, actual)] = confusion.get((expected, actual), 0) + 1

        correct, penalty, reason = score_result(
            actual, expected, case["expected"], result
        )
        if correct:
            n_correct += 1
            if args.verbose:
                print(f"  ✓ {case['id']}: {expected}")
        else:
            failures.append((case["id"], case["description"], expected, actual, reason, penalty))
            total_penalty += penalty
            if args.verbose:
                print(f"  ✗ {case['id']}: expected {expected}, got {actual} ({reason}) [penalty={penalty}]")

    n_total = len(cases)
    accuracy = n_correct / n_total

    print()
    print("=" * 70)
    print(f"Calibration benchmark v1 — {n_total} cases")
    print("=" * 70)
    print(f"Correct: {n_correct}/{n_total} ({accuracy:.1%})")
    print(f"Weighted error: {total_penalty}")
    print()
    print("Confusion matrix (expected → actual, counts):")
    states = ["KNOW", "UNCERTAIN", "UNKNOWN"]
    print(f"  {'':<12}{'KNOW':>10}{'UNCERTAIN':>12}{'UNKNOWN':>10}")
    for exp in states:
        row = f"  {exp:<12}"
        for act in states:
            row += f"{confusion.get((exp, act), 0):>10}"
            if act == "UNCERTAIN":
                row = row[:-10] + f"{confusion.get((exp, act), 0):>12}"
        print(row)
    print()

    if failures and not args.verbose:
        print("Failures:")
        for fid, desc, exp, act, reason, pen in failures:
            print(f"  {fid}: expected {exp}, got {act} [penalty={pen}]")
            print(f"    {desc}")
        print()

    return 0 if n_correct == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
