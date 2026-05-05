"""Activation decay for working memory (Phase 5.11)."""

from __future__ import annotations

import math
import time


def elapsed_minutes(t0: float, t1: float | None = None) -> float:
    t1 = time.time() if t1 is None else t1
    return max(0.0, (t1 - t0) / 60.0)


def decay_activation(
    activation: float,
    *,
    elapsed_minutes: float,
    half_life_minutes: float,
) -> float:
    if half_life_minutes <= 0:
        return activation
    return float(activation * (0.5 ** (elapsed_minutes / half_life_minutes)))
