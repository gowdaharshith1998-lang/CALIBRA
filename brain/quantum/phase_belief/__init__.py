"""
Phase-encoded belief representations (Wave B).

This package implements a small quantum-like amplitude interface for encoding
contradictions/interference via complex phases.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like Bayesian/cognition work on contextuality and concept combinations).
"""

from __future__ import annotations

from .belief import PhaseEncodedBelief
from .phase_derivation import derive_phase, wrap_phase
from .interference import (
    InterferenceMode,
    InterferenceResult,
    combine_amplitudes,
    classify_interference,
)

__all__ = [
    "PhaseEncodedBelief",
    "derive_phase",
    "wrap_phase",
    "InterferenceMode",
    "InterferenceResult",
    "combine_amplitudes",
    "classify_interference",
]

