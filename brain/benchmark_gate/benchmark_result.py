"""Benchmark result model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchmarkResult:
    case_id: str
    passed: bool
    score: float
    reasons: tuple[str, ...]


__all__ = ["BenchmarkResult"]
