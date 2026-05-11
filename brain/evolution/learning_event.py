"""Learning-event types for verified updates."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


LearningEventType = Literal[
    "query_answered",
    "belief_observed",
    "skill_candidate",
    "contradiction_detected",
    "stale_fact_detected",
    "model_output_verified",
]


@dataclass
class LearningEvent:
    id: str
    event_type: str
    created_at: datetime
    summary: str
    input_text: str | None = None
    output_text: str | None = None
    node_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    should_train_later: bool = False

    def __post_init__(self) -> None:
        if self.created_at.tzinfo is None:
            self.created_at = self.created_at.replace(tzinfo=timezone.utc)
            return
        self.created_at = self.created_at.astimezone(timezone.utc)
