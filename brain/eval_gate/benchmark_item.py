"""Single benchmark item."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkItem:
    id: str
    category: str
    query: str
    expected: str
    answer: str
