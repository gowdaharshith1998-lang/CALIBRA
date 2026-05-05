"""
Tensor-network (MPS / tensor-train) utilities for Calibra (Path D, Phase 5.23, Wave C).

This package provides a small, dependency-light implementation of TT-SVD (a.k.a.
tensor-train / MPS compression) for *small* dense tensors, suitable for experiments
and unit tests.

If `quimb` is available, it can be used externally for larger-scale tensor network
workflows; this repository's implementation intentionally remains numpy-only to
avoid optional dependency coupling.

Citations (plain text):
- Orús (2014), A practical introduction to tensor networks: Matrix product states and projected entangled pair states.
- Schollwöck (2011), The density-matrix renormalization group in the age of matrix product states.
- Stoudenmire & Schwab (2016), Supervised learning with tensor networks.
"""

from __future__ import annotations

from .tt import TTCore, tt_marginal, tt_reconstruct, tt_svd_compress

__all__ = [
    "TTCore",
    "tt_svd_compress",
    "tt_reconstruct",
    "tt_marginal",
]

