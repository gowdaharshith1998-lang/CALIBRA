"""Curiosity / EIG engine (Phase 5.15)."""

from brain.curiosity.eig import (
    EIGResult,
    categorical_entropy_probs,
    compute,
    eig_clarify_categorical,
)
from brain.curiosity.store import CuriosityStore
from brain.curiosity.scanner import maybe_scan_curiosity
from brain.curiosity.interference_reasoner import (
    Hypothesis,
    InterferenceReasoningResult,
    detect_contention,
    modulated_eig,
    interference_reason,
)

__all__ = [
    "CuriosityStore",
    "maybe_scan_curiosity",
    "categorical_entropy_probs",
    "compute",
    "EIGResult",
    "eig_clarify_categorical",
    "Hypothesis",
    "InterferenceReasoningResult",
    "detect_contention",
    "interference_reason",
    "modulated_eig",
]
