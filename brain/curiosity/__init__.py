"""Curiosity / EIG engine (Phase 5.15)."""

from brain.curiosity.eig import categorical_entropy_probs, eig_clarify_categorical
from brain.curiosity.store import CuriosityStore
from brain.curiosity.scanner import maybe_scan_curiosity

__all__ = [
    "CuriosityStore",
    "maybe_scan_curiosity",
    "categorical_entropy_probs",
    "eig_clarify_categorical",
]
