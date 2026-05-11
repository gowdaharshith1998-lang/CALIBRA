"""Planned actions derived from autonomous intents."""

from __future__ import annotations

from dataclasses import dataclass, field

from .intent import ActionIntent


_STATUSES = {
    "planned",
    "blocked",
    "requires_approval",
    "approved",
    "executed",
    "failed",
    "skipped",
}


@dataclass
class PlannedAction:
    id: str
    intent: ActionIntent
    status: str = "planned"
    result_summary: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("PlannedAction.id must be non-empty")
        if self.status not in _STATUSES:
            raise ValueError(f"invalid planned action status: {self.status!r}")


__all__ = ["PlannedAction"]
