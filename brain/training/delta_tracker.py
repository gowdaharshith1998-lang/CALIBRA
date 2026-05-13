"""Track raw parameter deltas for safety checks."""

from __future__ import annotations


def delta_norm(values: tuple[float, ...]) -> float:
    return float(sum(v * v for v in values) ** 0.5)


def exceeds_limit(values: tuple[float, ...], limit: float) -> bool:
    return delta_norm(values) > limit
