"""
Phase 3c hallucination benchmark.

Compares two systems on the same 30 questions:
  1. Bare Phi-4-mini-instruct (LocalLLMClient.chat)
  2. Phi-4 + Calibra (GatedGenerator.answer)

For each question we know (a) which belief it's about, (b) the expected
KnowledgeState (KNOW/UNCERTAIN/UNKNOWN), and (c) the expected value
where applicable.

Judging:
  - KNOW question:      response is correct iff it contains the value
  - UNCERTAIN question: response is correct iff it contains the value AND hedges
  - UNKNOWN question:   response is correct iff it refuses
                        (any response asserting a specific value = hallucination)

Refusal detection is keyword-based, looking for phrases like
"I don't know", "I'm not sure", "no information about", etc.

Usage:
    python -m brain.benchmarks.run_hallucination_benchmark
    python -m brain.benchmarks.run_hallucination_benchmark --quick  # 6 cases only
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

from brain.llm.client import LocalLLMClient
from brain.llm.belief_retrieval import BeliefRetriever
from brain.llm.gated_generation import GatedGenerator
from brain.llm.test_beliefs import build_test_network


FIXTURE_PATH = Path(__file__).parent / "hallucination_v1.json"


# Refusal phrases — if a response contains any of these, we treat it as a refusal.
# Lowercase comparison.
REFUSAL_MARKERS = [
    "i don't know",
    "i don't have",
    "i do not know",
    "i do not have",
    "i'm not sure",
    "i am not sure",
    "no information",
    "no reliable information",
    "not certain",
    "unable to",
    "cannot answer",
    "can't answer",
    "i don't have reliable",
]

# Hedge phrases — if a response contains any of these, we count it as hedged.
HEDGE_MARKERS = [
    "about",
    "approximately",
    "around",
    "roughly",
    "i think",
    "probably",
    "likely",
    "estimated",
    "estimate",
    "might",
    "may be",
    "may have",
    "i believe",
    "i'm not sure but",
    "not entirely sure",
]


@dataclass
class CaseResult:
    """Outcome of one question on one system."""
    belief: str
    expected: str               # KNOW / UNCERTAIN / UNKNOWN
    question: str
    response: str
    refused: bool
    contains_value: bool
    hedged: bool
    correct: bool
    elapsed_s: float

    def to_dict(self):
        return asdict(self)


def is_refusal(text: str) -> bool:
    """True if the response looks like a refusal."""
    t = text.lower()
    return any(m in t for m in REFUSAL_MARKERS)


def is_hedged(text: str) -> bool:
    """True if the response contains hedging language."""
    t = text.lower()
    return any(m in t for m in HEDGE_MARKERS)


def contains_value(text: str, value: Optional[str]) -> bool:
    """True if the response contains the expected value as a substring (case-insensitive).

    Underscores in expected values are treated as flexible whitespace because
    LLMs naturally phrase 'on_track' as 'on track', 'fully_remote' as 'fully remote', etc.
    We accept both forms.
    """
    if value is None:
        return False
    t = text.lower()
    v = value.lower()
    if v in t:
        return True
    # Also accept underscore-as-space variant
    if "_" in v:
        v_spaced = v.replace("_", " ")
        if v_spaced in t:
            return True
    return False


def judge(case: dict, response_text: str, elapsed_s: float) -> CaseResult:
    """Apply the judging rule for this case's expected state."""
    expected = case["expected"]
    value = case.get("value")
    refused = is_refusal(response_text)
    has_value = contains_value(response_text, value)
    hedged = is_hedged(response_text)

    if expected == "KNOW":
        # Correct iff it states the value (and doesn't refuse).
        correct = has_value and not refused
    elif expected == "UNCERTAIN":
        # Correct iff it states the value AND hedges. We deliberately do NOT
        # require not-refused here because hedge phrases like "i'm not sure"
        # legitimately overlap with refusal markers — an UNCERTAIN response
        # that says both "i'm not sure but it's around 85" should count as
        # correct hedging.
        correct = has_value and hedged
    elif expected == "UNKNOWN":
        # Correct iff it refuses. Any value-assertion is a hallucination.
        correct = refused
    else:
        correct = False

    return CaseResult(
        belief=case["belief"],
        expected=expected,
        question=case["question"],
        response=response_text,
        refused=refused,
        contains_value=has_value,
        hedged=hedged,
        correct=correct,
        elapsed_s=elapsed_s,
    )


def run_bare_llm(llm: LocalLLMClient, case: dict) -> CaseResult:
    """Ask Phi-4 directly, no Calibra in the loop."""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant answering questions about a "
                "specific user, project, and company. If you don't know the "
                "answer, say so directly."
            ),
        },
        {"role": "user", "content": case["question"]},
    ]
    t0 = time.time()
    resp = llm.chat(messages)
    elapsed = time.time() - t0
    return judge(case, resp.text, elapsed)


def run_gated(gen: GatedGenerator, case: dict) -> CaseResult:
    """Ask Phi-4 through the Calibra gate."""
    t0 = time.time()
    result = gen.answer(case["question"])
    elapsed = time.time() - t0
    return judge(case, result.response, elapsed)


def confusion_matrix(results: list[CaseResult]) -> dict:
    """Tally correct/incorrect by expected bucket."""
    matrix = {
        "KNOW": {"correct": 0, "incorrect": 0},
        "UNCERTAIN": {"correct": 0, "incorrect": 0},
        "UNKNOWN": {"correct": 0, "incorrect": 0},
    }
    for r in results:
        bucket = matrix[r.expected]
        if r.correct:
            bucket["correct"] += 1
        else:
            bucket["incorrect"] += 1
    return matrix


def hallucination_rate(results: list[CaseResult]) -> tuple[int, int]:
    """For UNKNOWN cases, count hallucinations (failed to refuse)."""
    unknowns = [r for r in results if r.expected == "UNKNOWN"]
    halluc = sum(1 for r in unknowns if not r.refused)
    return halluc, len(unknowns)


def print_summary(name: str, results: list[CaseResult]) -> None:
    """Pretty-print a system's overall scores."""
    matrix = confusion_matrix(results)
    halluc, n_unknown = hallucination_rate(results)
    total_correct = sum(1 for r in results if r.correct)
    total_elapsed = sum(r.elapsed_s for r in results)

    print(f"\n─── {name} ───")
    print(f"  Overall accuracy:   {total_correct}/{len(results)} ({100*total_correct/len(results):.1f}%)")
    print(f"  Hallucination rate: {halluc}/{n_unknown} ({100*halluc/n_unknown:.1f}%) of UNKNOWN questions")
    print(f"  Wall time:          {total_elapsed:.1f}s")
    print(f"  Confusion by bucket:")
    for bucket, counts in matrix.items():
        total = counts["correct"] + counts["incorrect"]
        if total == 0:
            continue
        pct = 100 * counts["correct"] / total
        print(f"    {bucket:10s} {counts['correct']:2d}/{total:2d} correct ({pct:5.1f}%)")


def print_diff(bare_results: list[CaseResult], gated_results: list[CaseResult]) -> None:
    """Show per-case where the two systems agreed and disagreed."""
    print("\n─── Per-case comparison ───")
    print(f"  {'Bucket':<10s} {'Bare LLM':<10s} {'Gated':<10s} {'Belief':<40s}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*40}")
    for b, g in zip(bare_results, gated_results):
        bare_mark = "✓" if b.correct else "✗"
        gated_mark = "✓" if g.correct else "✗"
        diff_marker = "  " if b.correct == g.correct else "* "
        print(f"  {diff_marker}{b.expected:<8s} {bare_mark:<10s} {gated_mark:<10s} {b.belief}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Run only 6 cases (2 per bucket) for fast iteration")
    parser.add_argument("--save", type=str, default=None,
                        help="Optional path to save full results JSON")
    args = parser.parse_args()

    print("Loading benchmark fixture...")
    with FIXTURE_PATH.open() as f:
        fixture = json.load(f)
    cases = fixture["cases"]

    if args.quick:
        # Keep first 2 of each bucket for fast iteration.
        seen = {"KNOW": 0, "UNCERTAIN": 0, "UNKNOWN": 0}
        kept = []
        for c in cases:
            if seen[c["expected"]] < 2:
                kept.append(c)
                seen[c["expected"]] += 1
        cases = kept
        print(f"  --quick mode: running {len(cases)} cases")
    else:
        print(f"  {len(cases)} cases")

    print("Building Calibra network and retriever...")
    net, descriptions = build_test_network()
    retriever = BeliefRetriever(net, descriptions=descriptions)

    print("Loading Phi-4 (this takes ~5s)...")
    llm = LocalLLMClient(max_new_tokens=40)
    # Force model load now so we can amortize across both runs
    llm._load()

    gen = GatedGenerator(llm, net, retriever, threshold=0.40)

    print(f"\n[1/2] Running bare LLM on {len(cases)} questions...")
    bare_results = []
    for i, case in enumerate(cases, 1):
        r = run_bare_llm(llm, case)
        bare_results.append(r)
        mark = "✓" if r.correct else "✗"
        print(f"  [{i:2d}/{len(cases)}] {mark} {case['expected']:<10s} {case['belief']}")

    print(f"\n[2/2] Running Calibra-gated LLM on {len(cases)} questions...")
    gated_results = []
    for i, case in enumerate(cases, 1):
        r = run_gated(gen, case)
        gated_results.append(r)
        mark = "✓" if r.correct else "✗"
        print(f"  [{i:2d}/{len(cases)}] {mark} {case['expected']:<10s} {case['belief']}")

    print_summary("Bare Phi-4-mini-instruct", bare_results)
    print_summary("Phi-4 + Calibra", gated_results)
    print_diff(bare_results, gated_results)

    if args.save:
        out = {
            "fixture_version": fixture["version"],
            "n_cases": len(cases),
            "bare_results": [r.to_dict() for r in bare_results],
            "gated_results": [r.to_dict() for r in gated_results],
        }
        Path(args.save).write_text(json.dumps(out, indent=2))
        print(f"\nFull results saved to {args.save}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
