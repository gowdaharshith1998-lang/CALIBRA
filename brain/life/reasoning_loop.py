"""Reasoning loop wrappers for life runtime."""

from __future__ import annotations

from .runtime import AnswerResult, LifeRuntime, SynthesisResult


def run_ask(runtime: LifeRuntime, query: str) -> AnswerResult:
    return runtime.ask(query)


def run_context(runtime: LifeRuntime, query: str):
    return runtime.context(query)


def run_synthesis(runtime: LifeRuntime, query: str) -> SynthesisResult:
    return runtime.synth(query)

