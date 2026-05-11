"""Dataset export manifest."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class DatasetManifest:
    id: str
    created_at: datetime
    example_count: int
    types: dict[str, int]
    min_quality: float
    max_quality: float
    metadata: dict = field(default_factory=dict)


__all__ = ["DatasetManifest"]
