"""Regression gate for benchmark-driven changes."""

from __future__ import annotations

from .eval_report import EvalReport


def passes_all_gates(
    items: tuple[EvalReport, ...],
    *,
    min_faithfulness: float = 0.25,
    max_hallucination: float = 0.5,
) -> bool:
    return all(
        item.passed()
        and item.faithfulness >= min_faithfulness
        and item.hallucination <= max_hallucination
        for item in items
    )
