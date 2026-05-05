"""
Tensor-train (TT) / matrix product state (MPS) compression via TT-SVD.

This module implements a numpy-only TT-SVD routine for compressing dense tensors
into a list of TT cores (3D tensors with shape (r_k, n_k, r_{k+1})), and a
reconstruction routine that contracts these cores back into the dense tensor.

Design notes / tradeoffs:
- Prefer `quimb` when available for production-scale tensor networks; it is not
  a dependency here. If `quimb` is missing, this implementation remains fully
  functional for small synthetic tensors (the test target).
- This implementation focuses on correctness and clean failure modes rather
  than maximum performance.

Citations (plain text):
- Orús (2014), A practical introduction to tensor networks: Matrix product states and projected entangled pair states.
- Schollwöck (2011), The density-matrix renormalization group in the age of matrix product states.
- Stoudenmire & Schwab (2016), Supervised learning with tensor networks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


TTCore = np.ndarray


def _validate_tensor_for_tt(tensor: np.ndarray) -> None:
    if not isinstance(tensor, np.ndarray):
        raise TypeError("tensor must be a numpy.ndarray")
    if tensor.ndim < 1:
        raise ValueError("tensor must have at least 1 dimension")
    if any(d <= 0 for d in tensor.shape):
        raise ValueError(f"tensor shape must be positive in all dims, got {tensor.shape}")
    if not np.isfinite(tensor).all():
        raise ValueError("tensor must contain only finite values")


def _validate_max_bond(max_bond: int) -> None:
    if not isinstance(max_bond, int):
        raise TypeError("max_bond must be an int")
    if max_bond < 1:
        raise ValueError("max_bond must be >= 1")


def tt_svd_compress(tensor: np.ndarray, max_bond: int) -> list[TTCore]:
    """
    Compress a dense tensor into TT cores using TT-SVD.

    Args:
        tensor: Dense input tensor with shape (n1, n2, ..., nd).
        max_bond: Maximum TT bond dimension (rank truncation cap) at each split.

    Returns:
        A list of TT cores. For d=1, returns a single core of shape (1, n1, 1).
    """
    _validate_tensor_for_tt(tensor)
    _validate_max_bond(max_bond)

    # Handle degenerate 1D case explicitly.
    if tensor.ndim == 1:
        n1 = tensor.shape[0]
        return [tensor.reshape(1, n1, 1).astype(float, copy=False)]

    # Work with float64 for numerical stability in probability tensors.
    x = np.asarray(tensor, dtype=float)
    dims = x.shape
    d = len(dims)

    cores: list[TTCore] = []
    r_prev = 1
    unfolding = x

    for k in range(d - 1):
        n_k = dims[k]
        unfolding = unfolding.reshape(r_prev * n_k, -1)

        # Economy SVD; numpy returns singular values sorted descending.
        u, s, vh = np.linalg.svd(unfolding, full_matrices=False)

        # Rank truncation capped by max_bond.
        r_next = int(min(max_bond, s.size))
        u = u[:, :r_next]
        s = s[:r_next]
        vh = vh[:r_next, :]

        core = u.reshape(r_prev, n_k, r_next)
        cores.append(core)

        # Propagate remainder: diag(s) @ vh, reshaped back to tensor for next split.
        unfolding = (s[:, None] * vh).reshape(r_next, *dims[k + 1 :])
        r_prev = r_next

    # Last core: shape (r_{d-1}, n_d, 1)
    last = unfolding.reshape(r_prev, dims[-1], 1)
    cores.append(last)

    return cores


def tt_reconstruct(cores: Sequence[TTCore]) -> np.ndarray:
    """
    Reconstruct a dense tensor by contracting TT cores.

    Args:
        cores: Sequence of TT cores, each shaped (r_k, n_k, r_{k+1}).

    Returns:
        Dense tensor with shape (n1, ..., nd).
    """
    if not isinstance(cores, (list, tuple)):
        raise TypeError("cores must be a sequence of numpy arrays")
    if len(cores) == 0:
        raise ValueError("cores must be a non-empty sequence")

    # Validate cores and infer mode sizes.
    mode_sizes: list[int] = []
    r_prev = None
    for i, g in enumerate(cores):
        if not isinstance(g, np.ndarray):
            raise TypeError(f"core {i} must be a numpy.ndarray")
        if g.ndim != 3:
            raise ValueError(f"core {i} must be 3D with shape (r, n, r'), got {g.shape}")
        if any(d <= 0 for d in g.shape):
            raise ValueError(f"core {i} shape must be positive, got {g.shape}")
        if not np.isfinite(g).all():
            raise ValueError(f"core {i} must contain only finite values")

        r_i, n_i, r_ip1 = g.shape
        mode_sizes.append(n_i)
        if i == 0:
            if r_i != 1:
                raise ValueError(f"first core left rank must be 1, got {r_i}")
        else:
            assert r_prev is not None
            if r_i != r_prev:
                raise ValueError(
                    f"rank mismatch between core {i-1} and {i}: {r_prev} != {r_i}"
                )
        r_prev = r_ip1

    if r_prev != 1:
        raise ValueError(f"last core right rank must be 1, got {r_prev}")

    # Sequential contraction along bond dimensions.
    acc = cores[0]  # (1, n1, r2)
    for g in cores[1:]:
        # acc: (r, ...modes..., r_mid), g: (r_mid, n, r_next)
        acc = np.tensordot(acc, g, axes=([acc.ndim - 1], [0]))
        # Result shape: (1, n1, ..., n_k, r_next)

    # Squeeze boundary ranks (both should be 1).
    acc = np.squeeze(acc, axis=(0, acc.ndim - 1))
    return acc.reshape(*mode_sizes)


@dataclass(frozen=True)
class MarginalResult:
    axes_kept: tuple[int, ...]
    tensor: np.ndarray


def tt_marginal(cores: Sequence[TTCore], axes_kept: Iterable[int]) -> MarginalResult:
    """
    Convenience: compute a marginal over a small TT-represented probability tensor.

    This is intentionally implemented via reconstruction + summation since the
    intended use in this codebase is small synthetic tensors and tests.
    """
    axes_kept_t = tuple(int(a) for a in axes_kept)
    dense = tt_reconstruct(cores)
    if dense.ndim == 0:
        raise ValueError("cannot marginalize a scalar")
    if len(axes_kept_t) == 0:
        return MarginalResult(axes_kept=(), tensor=np.array(dense.sum(), dtype=float))
    if any(a < 0 or a >= dense.ndim for a in axes_kept_t):
        raise ValueError(f"axes_kept out of bounds for ndim={dense.ndim}: {axes_kept_t}")

    axes_sum = tuple(a for a in range(dense.ndim) if a not in set(axes_kept_t))
    out = dense.sum(axis=axes_sum)
    return MarginalResult(axes_kept=axes_kept_t, tensor=np.asarray(out, dtype=float))

