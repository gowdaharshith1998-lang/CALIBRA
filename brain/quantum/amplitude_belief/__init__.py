"""
Amplitude-based quantum belief (Born rule + unitary updates).

This package implements a small "quantum-like cognition" primitive: a complex
state vector over labeled basis outcomes, updated by unitary operators and
measured via the Born rule.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like cognition / quantum-like Bayesian work on contextuality).
"""

from __future__ import annotations

from .quantum_belief import QuantumBelief
from .bridge import from_probabilities, from_categorical, to_probabilities, to_categorical
from .unitary import unitary_update

__all__ = [
    "QuantumBelief",
    "from_probabilities",
    "from_categorical",
    "to_probabilities",
    "to_categorical",
    "unitary_update",
]

