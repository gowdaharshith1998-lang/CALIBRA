"""In-memory autonomy planning log."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class AutonomyLogEvent:
    id: str
    event_type: str
    summary: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("AutonomyLogEvent.id must be non-empty")
        if not self.event_type.strip():
            raise ValueError("AutonomyLogEvent.event_type must be non-empty")
        self.created_at = _utc(self.created_at)


class AutonomyLog:
    def __init__(self) -> None:
        self._events: list[AutonomyLogEvent] = []

    def append(self, event: AutonomyLogEvent) -> AutonomyLogEvent:
        self._events.append(event)
        return event

    def list(self, event_type: str | None = None) -> list[AutonomyLogEvent]:
        if event_type is None:
            return list(self._events)
        return [event for event in self._events if event.event_type == event_type]


__all__ = ["AutonomyLog", "AutonomyLogEvent"]
