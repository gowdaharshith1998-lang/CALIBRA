"""Replay event model for offline review loops."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import get_args, Literal


ReplayType = Literal[
    "memory_review",
    "skill_candidate",
    "immune_repair",
    "training_candidate",
    "summary",
]


_VALID_TYPES = set(get_args(ReplayType))


def _normalize_ts(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass
class ReplayEvent:
    id: str
    replay_type: str
    source_ids: tuple[str, ...]
    summary: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ReplayEvent.id must be non-empty")
        if self.replay_type not in _VALID_TYPES:
            raise ValueError(f"invalid replay_type: {self.replay_type!r}")
        if not self.summary.strip():
            raise ValueError("ReplayEvent.summary must be non-empty")
        self.created_at = _normalize_ts(self.created_at)


__all__ = ["ReplayEvent", "ReplayType"]
