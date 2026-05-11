"""Benchmark case model."""

from __future__ import annotations

from dataclasses import dataclass, field


_TASK_TYPES = {
    "skill_match",
    "context_compile",
    "immune_detection",
    "planner_policy",
    "dataset_filter",
}


@dataclass
class BenchmarkCase:
    id: str
    task_type: str
    input_text: str
    expected_terms: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("BenchmarkCase.id must be non-empty")
        if self.task_type not in _TASK_TYPES:
            raise ValueError(f"invalid task_type: {self.task_type!r}")
        if not self.input_text.strip():
            raise ValueError("BenchmarkCase.input_text must be non-empty")


__all__ = ["BenchmarkCase"]
