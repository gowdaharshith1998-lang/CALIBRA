"""Replay output container."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from .replay_event import ReplayEvent


@dataclass
class ReplayResult:
    id: str
    created_at: datetime
    events: tuple[ReplayEvent, ...]
    recommended_actions: tuple[str, ...]
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            self.created_at = self.created_at.replace(tzinfo=UTC)
        else:
            self.created_at = self.created_at.astimezone(UTC)
