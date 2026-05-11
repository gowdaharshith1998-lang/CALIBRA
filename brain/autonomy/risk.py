"""Risk ranking helpers for autonomous actions."""

from __future__ import annotations

from typing import Literal


ActionRisk = Literal["low", "medium", "high", "critical"]
ActionReversibility = Literal[
    "reversible", "partially_reversible", "irreversible", "unknown"
]

_RISK_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def risk_rank(risk: str) -> int:
    if risk not in _RISK_RANK:
        raise ValueError(f"invalid risk: {risk!r}")
    return _RISK_RANK[risk]


def requires_approval_for_risk(risk: str) -> bool:
    return risk_rank(risk) >= _RISK_RANK["high"]


__all__ = ["ActionRisk", "ActionReversibility", "requires_approval_for_risk", "risk_rank"]
