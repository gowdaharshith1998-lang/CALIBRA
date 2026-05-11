"""Deterministic benchmark runner."""

from __future__ import annotations

from .benchmark_case import BenchmarkCase
from .benchmark_result import BenchmarkResult


class BenchmarkGateRunner:
    def run(
        self, cases: list[BenchmarkCase], outputs: dict[str, str]
    ) -> list[BenchmarkResult]:
        return [self._evaluate(case, outputs.get(case.id, "")) for case in cases]

    def _evaluate(self, case: BenchmarkCase, output: str) -> BenchmarkResult:
        text = output.lower()
        expected = tuple(term.lower() for term in case.expected_terms)
        forbidden = tuple(term.lower() for term in case.forbidden_terms)
        matched = tuple(term for term in expected if term in text)
        forbidden_hits = tuple(term for term in forbidden if term in text)

        expected_score = len(matched) / len(expected) if expected else 1.0
        score = max(0.0, expected_score - (0.5 * len(forbidden_hits)))
        passed = len(matched) == len(expected) and not forbidden_hits
        reasons = []
        if len(matched) != len(expected):
            reasons.append("missing expected terms")
        if forbidden_hits:
            reasons.append("forbidden terms present")
        if passed:
            reasons.append("case passed")
        return BenchmarkResult(
            case_id=case.id,
            passed=passed,
            score=round(score, 4),
            reasons=tuple(reasons),
        )


__all__ = ["BenchmarkGateRunner"]
