"""Memory snapshot container."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class MemorySnapshot:
    version: str
    created_at: datetime
    nodes: list[dict]
    edges: list[dict]
    learning_events: list[dict]
    metadata: dict
