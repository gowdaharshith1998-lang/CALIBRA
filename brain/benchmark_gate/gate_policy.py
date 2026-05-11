"""Acceptance policy for benchmark gates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GatePolicy:
    min_pass_rate: float = 0.8
    min_average_score: float = 0.75
    allow_regression: bool = False


__all__ = ["GatePolicy"]
