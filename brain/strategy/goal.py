"""Goal object with identifiers for affect tagging and bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Goal:
    """A tractable unit of work referenced by strategy heuristics."""

    id: str
    label: str = ""
    tags: tuple[str, ...] = ()
