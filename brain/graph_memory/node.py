"""Node model for in-memory graph memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
from typing import get_args


NodeType = Literal[
    "belief",
    "evidence",
    "episode",
    "skill",
    "question",
    "contradiction",
    "policy",
    "world",
]


_VALID_NODE_TYPES = set(get_args(NodeType))


@dataclass
class GraphNode:
    id: str
    node_type: str
    text: str
    confidence: float = 0.5
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    source_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    phase: float = 0.0
    amplitude: complex = complex(1.0, 0.0)
    freshness: str | None = None
    trust: float = 0.5

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("GraphNode.id must be non-empty")
        if self.node_type not in _VALID_NODE_TYPES:
            raise ValueError(f"invalid node_type: {self.node_type!r}")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("GraphNode.confidence must be in [0, 1]")
        if not (0.0 <= self.trust <= 1.0):
            raise ValueError("GraphNode.trust must be in [0, 1]")
        if not self.text:
            raise ValueError("GraphNode.text must be non-empty")
