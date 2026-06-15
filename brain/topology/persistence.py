"""Persistent homology for small embedding point clouds.

We compute persistence diagrams (currently H0/H1) for a Euclidean point cloud
using a Vietoris–Rips filtration, primarily to detect robust 1-cycles that can
be interpreted as topological signatures of "structural holes".

References:
- Gunnar Carlsson (2009): "Topology and data", Bull. Amer. Math. Soc.
- Herbert Edelsbrunner & John Harer (2010): "Computational Topology:
  An Introduction", AMS.

Backend selection:
- Prefer `gudhi` if importable (fast, battle-tested; mention: GUDHI library).
- Otherwise, fall back to a minimal NumPy implementation of the standard
  column-reduction algorithm over Z2 for Rips complexes up to dimension 2.

Tradeoff of the fallback:
- Correct for toy inputs (small N) and sufficient for unit tests.
- Not optimized (quadratic/cubic behavior) and not intended for production use.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Backend = Literal["auto", "gudhi", "numpy"]


@dataclass(frozen=True)
class PersistenceResult:
    """Return type wrapper for persistence diagrams."""

    diagrams: dict[int, np.ndarray]
    backend: str
    filtration_max: float


def compute_persistence(
    points: np.ndarray,
    max_dim: int = 1,
    max_edge_length: float | None = None,
    backend: Backend = "auto",
) -> dict[int, np.ndarray]:
    """Compute persistence diagrams for a point cloud.

    Args:
        points: Array of shape (n_points, n_dims).
        max_dim: Maximum homology dimension to return (0 or 1 expected here).
        max_edge_length: Optional Rips edge cutoff. If None, uses the maximum
            pairwise distance in `points`.
        backend: "auto" prefers Gudhi; "numpy" forces fallback.

    Returns:
        Dict mapping homology dimension -> array of (birth, death) pairs.
        Infinite deaths are represented as `np.inf`.
    """
    pts = _as_points(points)
    if max_dim < 0 or max_dim > 1:
        raise ValueError("compute_persistence currently supports max_dim in {0, 1}")

    # Decide filtration max.
    dists = _pairwise_distances(pts)
    filt_max = float(np.max(dists)) if max_edge_length is None else float(max_edge_length)

    if backend in ("auto", "gudhi"):
        try:
            return _compute_persistence_gudhi(pts, max_dim=max_dim, max_edge_length=filt_max)
        except Exception:
            if backend == "gudhi":
                raise
            # auto -> fallback

    return _compute_persistence_numpy(pts, max_dim=max_dim, max_edge_length=filt_max)


def _as_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError("points must be 2D array of shape (n_points, n_dims)")
    if pts.shape[0] < 2:
        raise ValueError("points must contain at least 2 points")
    if not np.isfinite(pts).all():
        raise ValueError("points must be finite")
    return pts


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    # (n,1,d) - (1,n,d) -> (n,n,d) -> (n,n)
    diffs = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.sum(diffs * diffs, axis=-1))


def _compute_persistence_gudhi(
    points: np.ndarray, max_dim: int, max_edge_length: float
) -> dict[int, np.ndarray]:
    # Gudhi is optional dependency; keep import local.
    import gudhi  # type: ignore

    rips = gudhi.RipsComplex(points=points, max_edge_length=max_edge_length)
    st = rips.create_simplex_tree(max_dimension=max_dim + 1)
    st.compute_persistence()

    out: dict[int, np.ndarray] = {}
    for dim in range(max_dim + 1):
        pairs = st.persistence_intervals_in_dimension(dim)
        out[dim] = np.asarray(pairs, dtype=float) if len(pairs) else np.zeros((0, 2), dtype=float)
        # Gudhi uses +inf for essential classes sometimes; normalize to np.inf.
        if out[dim].size:
            out[dim][:, 1] = np.where(np.isfinite(out[dim][:, 1]), out[dim][:, 1], np.inf)
    return out


def _compute_persistence_numpy(
    points: np.ndarray, max_dim: int, max_edge_length: float
) -> dict[int, np.ndarray]:
    # Build Rips complex up to dimension 2 (needed to kill H1).
    dists = _pairwise_distances(points)
    n = points.shape[0]

    # Vertices with filtration 0.
    simplices: list[tuple[tuple[int, ...], int, float]] = [((i,), 0, 0.0) for i in range(n)]

    # Edges with filtration = distance, filtered by cutoff.
    for i in range(n):
        for j in range(i + 1, n):
            w = float(dists[i, j])
            if w <= max_edge_length:
                simplices.append(((i, j), 1, w))

    # Triangles with filtration = max edge distance, filtered by cutoff.
    if max_dim >= 1:
        # Only generate triangles when all three edges exist under cutoff.
        for i in range(n):
            for j in range(i + 1, n):
                dij = float(dists[i, j])
                if dij > max_edge_length:
                    continue
                for k in range(j + 1, n):
                    dik = float(dists[i, k])
                    djk = float(dists[j, k])
                    if dik <= max_edge_length and djk <= max_edge_length:
                        simplices.append(((i, j, k), 2, max(dij, dik, djk)))

    # Sort by filtration then dimension (Edelsbrunner-Harer convention).
    simplices.sort(key=lambda s: (s[2], s[1], s[0]))

    # Index simplices.
    index_of: dict[tuple[int, ...], int] = {}
    dim_of: list[int] = []
    filt_of: list[float] = []
    for idx, (verts, dim, filt) in enumerate(simplices):
        index_of[verts] = idx
        dim_of.append(dim)
        filt_of.append(filt)

    # Build boundary columns (as sorted numpy int arrays of row indices).
    boundary: list[np.ndarray] = []
    for verts, dim, _filt in simplices:
        if dim == 0:
            boundary.append(np.zeros((0,), dtype=np.int32))
            continue
        faces = []
        for t in range(len(verts)):
            face = verts[:t] + verts[t + 1 :]
            faces.append(index_of[face])
        faces.sort()
        boundary.append(np.asarray(faces, dtype=np.int32))

    # Standard persistence reduction over Z2 using symmetric difference of sets.
    low_of: dict[int, int] = {}  # row -> column with that low
    paired_birth_for_col: dict[int, int] = {}  # death_col -> birth_col

    reduced = [col.copy() for col in boundary]

    for j in range(len(reduced)):
        col = reduced[j]
        while col.size:
            low = int(col[-1])
            if low in low_of:
                # col = col XOR reduced[low_of[low]]
                col = _xor_sorted(col, reduced[low_of[low]])
            else:
                break
        reduced[j] = col
        if col.size:
            low = int(col[-1])
            low_of[low] = j
            paired_birth_for_col[j] = low

    # Extract persistence pairs for H0/H1.
    diagrams: dict[int, list[tuple[float, float]]] = {0: [], 1: []}

    paired_birth_cols = set(paired_birth_for_col.values())
    paired_death_cols = set(paired_birth_for_col.keys())

    for death_col, birth_row in paired_birth_for_col.items():
        birth_dim = dim_of[birth_row]
        if birth_dim > max_dim:
            continue
        birth = float(filt_of[birth_row])
        death = float(filt_of[death_col])
        diagrams[birth_dim].append((birth, death))

    # Essential classes: simplices that create a class and never get paired as a birth row.
    # In this ordering, births correspond to columns whose reduced column is empty.
    for j in range(len(reduced)):
        if j in paired_death_cols:
            continue  # kills something
        if reduced[j].size != 0:
            continue  # not a birth
        dim = dim_of[j]
        if dim > max_dim:
            continue
        if j in paired_birth_cols:
            continue
        diagrams[dim].append((float(filt_of[j]), np.inf))

    out: dict[int, np.ndarray] = {}
    for dim in range(max_dim + 1):
        pairs = diagrams.get(dim, [])
        arr = np.asarray(pairs, dtype=float) if pairs else np.zeros((0, 2), dtype=float)
        # Sort by persistence descending for convenience.
        if arr.size:
            pers = np.where(np.isfinite(arr[:, 1]), arr[:, 1] - arr[:, 0], np.inf)
            arr = arr[np.argsort(-pers)]
        out[dim] = arr

    return out


def _xor_sorted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Symmetric difference of sorted int arrays (Z2 addition)."""
    i = 0
    j = 0
    out: list[int] = []
    while i < a.size and j < b.size:
        av = int(a[i])
        bv = int(b[j])
        if av == bv:
            i += 1
            j += 1
        elif av < bv:
            out.append(av)
            i += 1
        else:
            out.append(bv)
            j += 1
    while i < a.size:
        out.append(int(a[i]))
        i += 1
    while j < b.size:
        out.append(int(b[j]))
        j += 1
    return np.asarray(out, dtype=np.int32)
