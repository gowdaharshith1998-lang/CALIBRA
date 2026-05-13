"""Reusable learning job envelope."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LearningJob:
    id: str
    kind: str
    scheduled_at: str
    status: str = "pending"
