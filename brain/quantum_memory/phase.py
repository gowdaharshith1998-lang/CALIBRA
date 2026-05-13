"""Phase scoring helpers used by quantum memory diagnostics."""

from __future__ import annotations

from datetime import datetime
from dataclasses import dataclass


@dataclass(frozen=True)
class NodePhase:
    agreement: float = 0.0
    contradiction: float = 0.0
    freshness: float = 0.5
    trust: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "agreement", _clamp(self.agreement))
        object.__setattr__(self, "contradiction", _clamp(self.contradiction))
        object.__setattr__(self, "freshness", _clamp(self.freshness))
        object.__setattr__(self, "trust", _clamp(self.trust))

    @property
    def contradiction_safe(self) -> float:
        return max(0.0, self.contradiction)


def compute_phase_factor(node) -> float:
    """Return a bounded phase confidence factor in [0, 1]."""
    phase = _coerce_phase(node)
    # Trust is the primary factor; freshness and agreement add mild support
    # while contradiction subtracts from confidence.
    score = (
        0.40 * phase.trust
        + 0.25 * phase.agreement
        + 0.20 * phase.freshness
        - 0.30 * phase.contradiction_safe
    )
    return _clamp(score)


def _coerce_phase(node) -> NodePhase:
    if isinstance(node, NodePhase):
        return node
    if hasattr(node, "phase") and isinstance(getattr(node, "phase", None), NodePhase):
        return getattr(node, "phase")

    return NodePhase(
        agreement=_coerce_float(getattr(node, "agreement", 0.0)),
        contradiction=_coerce_float(getattr(node, "contradiction", 0.0)),
        freshness=_coerce_freshness(getattr(node, "freshness", 0.5)),
        trust=_coerce_float(getattr(node, "trust", 0.5)),
    )


def _coerce_float(value: object) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _coerce_freshness(value: object) -> float:
    if value is None:
        return 0.5
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        parsed = _coerce_float(value)
        if value.strip() and value.strip().replace(".", "", 1).replace("-", "", 1).isdigit():
            return _clamp(parsed)
        try:
            timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            lowered = value.strip().lower()
            if lowered in {"fresh", "recent", "new"}:
                return 1.0
            if lowered in {"stale", "old"}:
                return 0.0
            return 0.5
        now = datetime.now(timestamp.tzinfo or None)
        age_seconds = (now - timestamp).total_seconds() if now >= timestamp else 0.0
        if age_seconds <= 0:
            return 1.0
        if age_seconds >= 86_400:
            return 0.0
        return max(0.0, min(1.0, 1.0 - age_seconds / 86_400))
    return _coerce_float(value)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


__all__ = ["NodePhase", "compute_phase_factor"]
