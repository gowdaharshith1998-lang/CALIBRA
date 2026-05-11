"""In-memory evolution log for learning events."""

from __future__ import annotations

from .learning_event import LearningEvent


class EvolutionLog:
    """Simple in-memory log of learning events."""

    def __init__(self) -> None:
        self._events: list[LearningEvent] = []

    def append(self, event: LearningEvent) -> LearningEvent:
        self._events.append(event)
        return event

    def list(self, *, event_type: str | None = None) -> list[LearningEvent]:
        if event_type is None:
            return list(self._events)
        return [event for event in self._events if event.event_type == event_type]

    def get(self, event_id: str) -> LearningEvent | None:
        for event in self._events:
            if event.id == event_id:
                return event
        return None
