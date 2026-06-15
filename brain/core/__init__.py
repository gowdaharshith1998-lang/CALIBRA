"""Core package exports.

The module intentionally keeps compatibility with historical imports while
exposing the Phase-4 Bayesian model reduction primitives.
"""

from .bmr import BMRSweepResult as BMRResult
from .bmr import bmr_sweep

__all__ = ["BMRResult", "bmr_sweep"]
