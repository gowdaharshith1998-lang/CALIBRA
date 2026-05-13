"""State representation for quantum-like traversal scoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NodeState:
    node_id: str
    relevance: float
    trust: float
    freshness: float
    evidence_strength: float
    centrality: float = 0.0
    agreement_boost: float = 0.0
    contradiction_penalty: float = 0.0
    weak_claim_penalty: float = 0.0
