"""
Stage 5c — threshold tuner via grid search.

Iterates over candidate values for the four calibration constants:
  CONFIDENCE_FLOOR
  CONFIDENCE_CEILING
  HIGH_SURPRISE_THRESHOLD
  LOW_PROBABILITY_THRESHOLD

For each combination, monkey-patches the constants in brain.core.calibration,
runs the full benchmark, and records (accuracy, weighted_error). Reports
the configuration with lowest weighted error (tie-breaking on highest
accuracy).

Usage:
    python brain/benchmarks/tune_thresholds.py
    python brain/benchmarks/tune_thresholds.py --top 10  # show top 10
"""

import argparse
import json
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from brain.benchmarks.run_calibration_benchmark import (
    build_network,
    run_query,
    score_result,
)
from brain.core import calibration as cal

# Grid search space — reasonable values around the current defaults.
GRID = {
    "CONFIDENCE_FLOOR": [0.20, 0.25, 0.30, 0.35, 0.40],
    "CONFIDENCE_CEILING": [0.70, 0.75, 0.80, 0.85, 0.90],
    "HIGH_SURPRISE_THRESHOLD": [2.0, 2.5, 3.0, 3.5, 4.0],
    "LOW_PROBABILITY_THRESHOLD": [0.10, 0.15, 0.20, 0.25, 0.30],
}


def evaluate_thresholds(cases, floor, ceiling, surprise, low_prob):
    """Run the benchmark with given thresholds and return (correct, total, penalty)."""
    # Monkey-patch
    cal.CONFIDENCE_FLOOR = floor
    cal.CONFIDENCE_CEILING = ceiling
    cal.HIGH_SURPRISE_THRESHOLD = surprise
    cal.LOW_PROBABILITY_THRESHOLD = low_prob

    n_correct = 0
    total_penalty = 0
    for case in cases:
        net = build_network(case)
        result = run_query(net, case["query"])
        actual = result.state.value
        expected = case["expected"]["state"]
        correct, penalty, _ = score_result(actual, expected, case["expected"], result)
        if correct:
            n_correct += 1
        else:
            total_penalty += penalty
    return n_correct, len(cases), total_penalty


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=5, help="Show top-N best configurations")
    parser.add_argument("--fixture", default=str(Path(__file__).parent / "calibration_v1.json"))
    args = parser.parse_args()

    with open(args.fixture) as f:
        cases = json.load(f)["cases"]

    # Save originals so we can restore them
    originals = {
        "CONFIDENCE_FLOOR": cal.CONFIDENCE_FLOOR,
        "CONFIDENCE_CEILING": cal.CONFIDENCE_CEILING,
        "HIGH_SURPRISE_THRESHOLD": cal.HIGH_SURPRISE_THRESHOLD,
        "LOW_PROBABILITY_THRESHOLD": cal.LOW_PROBABILITY_THRESHOLD,
    }

    keys = list(GRID.keys())
    combos = list(product(*[GRID[k] for k in keys]))
    print(f"Evaluating {len(combos)} threshold combinations...")
    print()

    results = []
    for i, combo in enumerate(combos):
        params = dict(zip(keys, combo, strict=False))
        n_correct, n_total, penalty = evaluate_thresholds(
            cases,
            **{
                "floor": params["CONFIDENCE_FLOOR"],
                "ceiling": params["CONFIDENCE_CEILING"],
                "surprise": params["HIGH_SURPRISE_THRESHOLD"],
                "low_prob": params["LOW_PROBABILITY_THRESHOLD"],
            },
        )
        results.append((penalty, -n_correct, i, params, n_correct, n_total))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(combos)} evaluated...")

    # Restore originals
    for k, v in originals.items():
        setattr(cal, k, v)

    # Sort: lowest penalty wins, tie-break on highest correct count
    results.sort()

    print()
    print("=" * 70)
    print(f"Top {args.top} configurations:")
    print("=" * 70)
    for _rank, (penalty, neg_correct, _idx, params, _correct, total) in enumerate(
        results[: args.top]
    ):
        n_correct = -neg_correct
        accuracy = n_correct / total
        print(
            f"\n#{i + 1}  accuracy={n_correct}/{total} ({accuracy:.1%})  weighted_error={penalty}"
        )
        for k, v in params.items():
            default = originals[k]
            marker = "" if v == default else "  ←"
            print(f"    {k:<28} {v:>6}{marker}")

    # Best
    best = results[0]
    print()
    print("=" * 70)
    print("Recommended configuration (lowest weighted error):")
    print("=" * 70)
    for k, v in best[3].items():
        print(f"  {k} = {v}")
    print()


if __name__ == "__main__":
    main()
