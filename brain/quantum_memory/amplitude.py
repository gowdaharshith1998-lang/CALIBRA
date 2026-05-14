"""Amplitude helpers for quantum-memory scoring and scoring-compatible output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class MemoryAmplitude:
    """Compatibility container used by old traversal selectors.

    ``MemoryAmplitude.score`` retains the historical meaning (a real-valued
    confidence score), while ``amplitude`` stores the complex representation
    used by new quantum math.
    """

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
    amplitude: complex = 0j


def compute_amplitude(
    relevance: float,
    trust: float,
    recency: float,
) -> complex:
    """Return a complex amplitude for the three canonical inputs.

    Magnitude follows the legacy weighted score; phase is set by temporal
    position (phase = ``2π * recency``).
    """
    magnitude = (
        0.35 * _to_float(relevance)
        + 0.20 * _to_float(trust)
        + 0.15 * _to_float(recency)
    )
    if magnitude < 0.0:
        magnitude = 0.0
    phase = float(_to_float(recency) % 1.0)
    return complex(magnitude * np.exp(1j * 2.0 * np.pi * phase))


def born_rule_probability(amp: complex) -> float:
    """Born-rule readout for a single complex amplitude."""
    return float(np.abs(amp) ** 2)


def score_from_components(
    *,
    relevance: float,
    trust: float,
    evidence_strength: float,
    freshness: float,
    centrality: float,
    agreement_boost: float,
    penalties: Mapping[str, float],
) -> float:
    """Return legacy-compatible nonnegative real score with the same inputs.

    This keeps existing call-sites in ``traversal.py`` working while all
    downstream uncertainty is now converted to complex amplitudes.
    """
    contradiction = penalties.get("contradiction_penalty", 0.0)
    weak = penalties.get("weak_claim_penalty", 0.0)
    duplicate = penalties.get("duplicate_penalty", 0.0)

    score = (
        relevance * 0.35
        + trust * 0.20
        + evidence_strength * 0.15
        + freshness * 0.10
        + centrality * 0.10
        + agreement_boost * 0.10
        - contradiction
        - weak
        - duplicate
    )
    return float(max(0.0, score))


def _to_float(value: object) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def amplitude_from_score(score: float, recency: float) -> complex:
    """Encode a scalar score back to an amplitude for transition paths."""
    return compute_amplitude(score, min(1.0, score), recency)


def score_from_amplitude(amp: complex) -> float:
    """Compatibility helper returning Born-probability."""
    return born_rule_probability(amp)


__all__ = [
    "MemoryAmplitude",
    "compute_amplitude",
    "born_rule_probability",
    "score_from_components",
    "amplitude_from_score",
    "score_from_amplitude",
]
