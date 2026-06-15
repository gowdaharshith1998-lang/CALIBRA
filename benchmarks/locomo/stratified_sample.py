"""Stratified sample of N questions from the full LoCoMo dataset.

Stratifies by conversation × category, using proportional allocation:
- Each conversation gets floor(n / n_convs) questions (+ 1 for first k convs
  to reach exactly n).
- Within each conversation, each category gets questions proportional to its
  share of that conversation's questions.

Usage:
    python -m benchmarks.locomo.stratified_sample \
        ~/.calibra/datasets/locomo/locomo.json \
        ~/.calibra/datasets/locomo/locomo_500.json \
        --n 500 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def sample_500(
    full: list[dict],
    *,
    n: int = 500,
    seed: int = 42,
) -> list[dict]:
    """Return n questions stratified by conversation × category.

    Args:
        full: list of conversation dicts (runner schema with 'questions' list).
        n:    target total number of questions.
        seed: RNG seed for reproducibility.

    Returns:
        List of conversation dicts with sampled questions. Conversations with
        zero questions are included (empty 'questions') so turn data is
        preserved for the calibra arm's ingestion.
    """
    rng = random.Random(seed)
    n_convs = len(full)
    if n_convs == 0:
        return []

    base_per_conv = n // n_convs
    remainder = n - base_per_conv * n_convs

    sampled_convs: list[dict] = []
    for i, conv in enumerate(full):
        target = base_per_conv + (1 if i < remainder else 0)
        all_q = conv.get("questions", [])
        n_all = len(all_q)

        if n_all == 0 or target == 0:
            sampled_qs: list[dict] = []
        elif n_all <= target:
            sampled_qs = list(all_q)
        else:
            # Group by category, sample proportionally
            by_cat: dict[str, list[dict]] = defaultdict(list)
            for q in all_q:
                by_cat[str(q.get("category", "unknown"))].append(q)

            sampled_qs = []
            for cat_qs in by_cat.values():
                cat_target = max(1, round(target * len(cat_qs) / n_all))
                sampled_qs.extend(rng.sample(cat_qs, min(cat_target, len(cat_qs))))

            # Trim or top-up to exact target
            if len(sampled_qs) > target:
                rng.shuffle(sampled_qs)
                sampled_qs = sampled_qs[:target]
            elif len(sampled_qs) < target:
                already = {id(q) for q in sampled_qs}
                remaining = [q for q in all_q if id(q) not in already]
                extra_n = min(target - len(sampled_qs), len(remaining))
                sampled_qs.extend(rng.sample(remaining, extra_n))

        sampled_convs.append(
            {
                "conversation_id": conv["conversation_id"],
                "turns": conv.get("turns", []),
                "questions": sampled_qs,
            }
        )

    return sampled_convs


def _print_stats(sampled: list[dict]) -> None:
    total = sum(len(c["questions"]) for c in sampled)
    cats: dict[str, int] = defaultdict(int)
    for c in sampled:
        for q in c["questions"]:
            cats[str(q.get("category", "unknown"))] += 1
    print(f"Total questions sampled: {total}")
    print(f"Conversations: {len(sampled)}")
    print("Questions per conversation:")
    for c in sampled:
        print(f"  {c['conversation_id']}: {len(c['questions'])}")
    print("Category distribution:", dict(sorted(cats.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Full locomo.json (runner schema)")
    ap.add_argument("output", type=Path, help="Output path for sampled dataset")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.input) as f:
        full = json.load(f)

    sampled = sample_500(full, n=args.n, seed=args.seed)
    _print_stats(sampled)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(sampled, f, indent=2)
    print(f"Written to {args.output}")
