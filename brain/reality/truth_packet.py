"""Truth packet model and conversion to graph nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from brain.graph_memory.node import GraphNode


@dataclass
class TruthPacket:
    claim: str
    source_id: str
    observed_at: datetime
    freshness: str
    confidence: float
    trust: float
    expires_at: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_graph_node(self) -> GraphNode:
        return GraphNode(
            id=self.source_id + ":truth",
            node_type="belief",
            text=self.claim,
            confidence=self.confidence,
            updated_at=self.observed_at,
            source_ids=(self.source_id,),
            metadata={"freshness_raw": self.freshness, **self.metadata},
            trust=self.trust,
            phase=0.0,
            amplitude=complex(self.confidence, 0.0),
            freshness=self.freshness,
        )
