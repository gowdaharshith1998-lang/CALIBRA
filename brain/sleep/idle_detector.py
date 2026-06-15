"""Idle detection — Phase 5.13."""

from __future__ import annotations

import os
import time
from collections.abc import Callable


class IdleDetector:
    """Tracks whether the brain has been observation-quiet long enough."""

    def __init__(
        self,
        *,
        last_ts: Callable[[], float],
        threshold_min: float | None = None,
    ) -> None:
        self._last_ts = last_ts
        env = os.environ.get("CALIBRA_IDLE_THRESHOLD_MIN")
        self.threshold_minutes = (
            float(threshold_min)
            if threshold_min is not None
            else (float(env) if env is not None else 5.0)
        )

    def is_idle(self, *, now: float | None = None) -> bool:
        if self.threshold_minutes <= 0:
            return True
        now_t = time.time() if now is None else now
        elapsed_min = max(0.0, (now_t - float(self._last_ts())) / 60.0)
        return elapsed_min >= self.threshold_minutes
