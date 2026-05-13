"""Amplitude math helpers for retrieval scoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryAmplitude:
    node_id: str
    score: float
    relevance: float
    trust: float
    evidence_strength: float
    freshness: float
    centrality: float
    agreement_boost: float
    penalties: dict[str, float]
    snippet: str = ""


def score_from_components(
    *,
    relevance: float,
    trust: float,
    evidence_strength: float,
    freshness: float,
    centrality: float,
    agreement_boost: float,
    penalties: dict[str, float],
) -> float:
    contradiction = penalties.get("contradiction_penalty", 0.0)
    weak = penalties.get("weak_claim_penalty", 0.0)
    duplicate = penalties.get("duplicate_penalty", 0.0)

    return max(
        0.0,
        (
            relevance * 0.35
            + trust * 0.20
            + evidence_strength * 0.15
            + freshness * 0.10
            + centrality * 0.10
            + agreement_boost * 0.10
            - contradiction
            - weak
            - duplicate
        ),
    )
