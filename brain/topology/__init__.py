"""Topological analysis utilities for Calibra Path D (Phase 5.21).

This package provides a small, self-contained TDA (topological data analysis)
surface for detecting *structural holes* (persistent 1-cycles) in embedding
point clouds and converting that signal into a coarse unknownness label.

References (foundational TDA / persistent homology texts):
- Gunnar Carlsson (2009): "Topology and data", Bull. Amer. Math. Soc.
- Herbert Edelsbrunner & John Harer (2010): "Computational Topology:
  An Introduction", AMS.

Implementation notes:
- We prefer the `gudhi` library for Vietoris–Rips persistence when available.
  If `gudhi` cannot be imported, we fall back to a tiny NumPy-based reduction
  routine that is **only intended for toy point clouds** (as used in tests).
  The fallback is correct for small inputs but is not optimized and should not
  be used for large-scale pipelines.
"""

from .persistence import compute_persistence
from .unknown import TopologicalUnknownReport, UnknownStatus, measure_unknown

__all__ = [
    "compute_persistence",
    "TopologicalUnknownReport",
    "UnknownStatus",
    "measure_unknown",
]

