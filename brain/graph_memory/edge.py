"""Edge model for in-memory graph memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from typing import get_args


EdgeType = Literal[
    "supports",
    "contradicts",
    "derived_from",
    "happened_before",
    "happened_after",
    "valid_during",
    "stale_after",
    "causes",
    "depends_on",
    "used_by_skill",
    "similar_to",
    "alternative_to",
]


_VALID_EDGE_TYPES = set(get_args(EdgeType))


@dataclass
class GraphEdge:
    id: str
    source_id: str
    target_id: str
    edge_type: str
    weight: float = 1.0
    confidence: float = 0.5
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("GraphEdge.id must be non-empty")
        if not self.source_id:
            raise ValueError("GraphEdge.source_id must be non-empty")
        if not self.target_id:
            raise ValueError("GraphEdge.target_id must be non-empty")
        if self.edge_type not in _VALID_EDGE_TYPES:
            raise ValueError(f"invalid edge_type: {self.edge_type!r}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("GraphEdge.confidence must be in [0, 1]")
        if not isinstance(self.weight, (int, float)):
            raise TypeError("GraphEdge.weight must be numeric")
