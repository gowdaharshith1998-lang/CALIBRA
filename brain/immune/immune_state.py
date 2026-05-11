"""Immune state lattice for fact safety."""

from __future__ import annotations

from typing import Literal


ImmuneState = Literal[
    "trusted",
    "watched",
    "contested",
    "quarantined",
    "deprecated",
    "repaired",
]


ImmuneRiskLevel = Literal["low", "medium", "high", "critical"]


__all__ = ["ImmuneState", "ImmuneRiskLevel"]
