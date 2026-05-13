"""Learning loop facade for explicit teaching operations."""

from __future__ import annotations

from .runtime import LifeRuntime, TeachResult


def run_teach(runtime: LifeRuntime, topic: str) -> TeachResult:
    return runtime.teach(topic)

