"""Topological unknownness signals for embedding spaces.

This module converts a local embedding neighborhood into a coarse
unknownness status. The intended use is to detect "unknown structural holes":
regions where a query embedding is far from known beliefs and where the local
geometry exhibits a persistent 1-cycle under a Vietoris–Rips filtration.

References:
- Gunnar Carlsson (2009): "Topology and data", Bull. Amer. Math. Soc.
- Herbert Edelsbrunner & John Harer (2010): "Computational Topology:
  An Introduction", AMS.

If `gudhi` is available, persistence is computed via the GUDHI library;
otherwise we fall back to a small NumPy implementation (see `persistence.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .persistence import compute_persistence


class UnknownStatus(StrEnum):
    KNOWN = "KNOWN"
    UNCERTAIN = "UNCERTAIN"
    UNKNOWN_STRUCTURAL = "UNKNOWN_STRUCTURAL"


@dataclass(frozen=True)
class TopologicalUnknownReport:
    status: UnknownStatus
    min_distance: float
    k_used: int
    cycle_max_persistence: float
    has_persistent_cycle: bool
    diagrams: dict[int, np.ndarray]


def measure_unknown(
    query_embedding: np.ndarray,
    belief_embeddings: np.ndarray,
    *,
    k: int = 24,
    known_distance: float = 0.35,
    uncertain_distance: float = 0.65,
    cycle_persistence_threshold: float = 0.12,
    persistence_backend: str = "auto",
) -> TopologicalUnknownReport:
    """Measure unknownness from distances + local H1 persistence.

    Policy:
    - If nearest belief is within `known_distance`: KNOWN.
    - Else if within `uncertain_distance`: UNCERTAIN.
    - Else (far): compute local persistence; if a persistent 1-cycle exists
      with persistence >= `cycle_persistence_threshold`, label as
      UNKNOWN_STRUCTURAL, otherwise remain UNCERTAIN.

    This keeps the phase self-contained (NumPy arrays only) and avoids wiring
    into the full Calibra belief graph in Phase 5.21.
    """
    q = _as_vector(query_embedding)
    B = _as_matrix(belief_embeddings)
    if B.shape[0] == 0:
        raise ValueError("belief_embeddings must contain at least one embedding")
    if B.shape[1] != q.shape[0]:
        raise ValueError("belief_embeddings dimension mismatch with query_embedding")

    dists = np.linalg.norm(B - q[None, :], axis=1)
    min_d = float(np.min(dists))

    # Decide k-NN neighborhood for topology.
    k_eff = int(min(max(3, k), B.shape[0]))
    nn_idx = np.argsort(dists)[:k_eff]
    neighborhood = B[nn_idx]

    diagrams: dict[int, np.ndarray] = {0: np.zeros((0, 2)), 1: np.zeros((0, 2))}
    cycle_max = 0.0
    has_cycle = False

    if min_d > uncertain_distance:
        diagrams = compute_persistence(neighborhood, max_dim=1, backend=persistence_backend)  # type: ignore[arg-type]
        h1 = diagrams.get(1, np.zeros((0, 2), dtype=float))
        if h1.size:
            pers = np.where(np.isfinite(h1[:, 1]), h1[:, 1] - h1[:, 0], np.inf)
            cycle_max = float(np.max(pers))
            has_cycle = bool(cycle_max >= cycle_persistence_threshold)

    if min_d <= known_distance:
        status = UnknownStatus.KNOWN
    elif min_d <= uncertain_distance:
        status = UnknownStatus.UNCERTAIN
    else:
        status = UnknownStatus.UNKNOWN_STRUCTURAL if has_cycle else UnknownStatus.UNCERTAIN

    return TopologicalUnknownReport(
        status=status,
        min_distance=min_d,
        k_used=k_eff,
        cycle_max_persistence=cycle_max,
        has_persistent_cycle=has_cycle,
        diagrams=diagrams,
    )


def _as_vector(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=float).reshape(-1)
    if v.size == 0:
        raise ValueError("query_embedding must be non-empty")
    if not np.isfinite(v).all():
        raise ValueError("query_embedding must be finite")
    return v


def _as_matrix(x: np.ndarray) -> np.ndarray:
    m = np.asarray(x, dtype=float)
    if m.ndim != 2:
        raise ValueError("belief_embeddings must be 2D array (n, d)")
    if not np.isfinite(m).all():
        raise ValueError("belief_embeddings must be finite")
    return m
