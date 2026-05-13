"""Reasoning trace for generated training examples."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReasoningTrace:
    example_id: str
    input: str
    output: str
    steps: tuple[str, ...]
