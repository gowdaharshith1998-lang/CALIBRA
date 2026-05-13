"""Faithfulness quality heuristic."""

from __future__ import annotations


def faithfulness_score(answer: str, expected: str) -> float:
    if not answer:
        return 0.0
    lower = answer.lower().strip()
    expected_set = {token for token in expected.lower().split() if token}
    if not expected_set:
        return 0.0

    hit = sum(1 for token in expected_set if token in lower)
    return min(1.0, hit / len(expected_set) + (0.2 if "?" not in lower else 0.0))
