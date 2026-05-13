"""Action loop wrapper for safe autonomy execution planning."""

from __future__ import annotations

from .runtime import LifeRuntime


def run_auto(runtime: LifeRuntime, goal: str):
    return runtime.auto(goal)

