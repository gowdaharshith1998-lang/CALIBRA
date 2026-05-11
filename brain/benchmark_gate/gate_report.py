"""Benchmark gate report evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from .benchmark_result import BenchmarkResult
from .gate_policy import GatePolicy


@dataclass
class GateReport:
    accepted: bool
    pass_rate: float
    average_score: float
    results: tuple[BenchmarkResult, ...]
    reasons: tuple[str, ...]


def evaluate_gate(results: list[BenchmarkResult], policy: GatePolicy) -> GateReport:
    total = len(results)
    passed_count = sum(1 for result in results if result.passed)
    pass_rate = passed_count / total if total else 0.0
    average_score = sum(result.score for result in results) / total if total else 0.0
    reasons: list[str] = []

    if pass_rate < policy.min_pass_rate:
        reasons.append("pass rate below threshold")
    if average_score < policy.min_average_score:
        reasons.append("average score below threshold")
    if not reasons:
        reasons.append("gate accepted")

    return GateReport(
        accepted=not reasons[:-1] if reasons == ["gate accepted"] else False,
        pass_rate=round(pass_rate, 4),
        average_score=round(average_score, 4),
        results=tuple(results),
        reasons=tuple(reasons),
    )


__all__ = ["GateReport", "evaluate_gate"]
