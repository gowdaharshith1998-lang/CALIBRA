"""Reflection loop utilities for quality checks and status summaries."""

from __future__ import annotations

from .runtime import LifeRuntime


def run_quality(runtime: LifeRuntime):
    return runtime.quality()


def run_status(runtime: LifeRuntime):
    return runtime.status()

