"""
Tests for TT-SVD (tensor-train / MPS) compression on small probability tensors.

Citations (plain text):
- Orús (2014), A practical introduction to tensor networks: Matrix product states and projected entangled pair states.
- Schollwöck (2011), The density-matrix renormalization group in the age of matrix product states.
- Stoudenmire & Schwab (2016), Supervised learning with tensor networks.
"""

from __future__ import annotations

import numpy as np
import pytest

from brain.quantum.tensor.tt import tt_marginal, tt_reconstruct, tt_svd_compress


def _as_prob_tensor(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        raise ValueError("cannot normalize empty tensor")
    x = np.maximum(x, 0.0)
    s = float(x.sum())
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError("cannot normalize tensor with non-positive sum")
    return x / s


def _fro(x: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(x, dtype=float).ravel(), ord=2))


def test_rejects_invalid_shapes_and_params():
    with pytest.raises(TypeError):
        tt_svd_compress([1, 2, 3], max_bond=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tt_svd_compress(np.array(1.0), max_bond=2)  # scalar
    with pytest.raises(ValueError):
        tt_svd_compress(np.zeros((2, 0, 3)), max_bond=2)
    with pytest.raises(ValueError):
        tt_svd_compress(np.zeros((2, 2)), max_bond=0)
    with pytest.raises(ValueError):
        tt_reconstruct([])
    with pytest.raises(ValueError):
        tt_reconstruct([np.zeros((2, 3))])  # not 3d


def test_1d_tensor_roundtrip_exact():
    x = _as_prob_tensor(np.array([0.2, 0.3, 0.5]))
    cores = tt_svd_compress(x, max_bond=1)
    y = tt_reconstruct(cores)
    assert y.shape == x.shape
    assert np.allclose(y, x, rtol=0.0, atol=1e-12)
    assert np.all(y >= -1e-15)
    assert np.isclose(float(y.sum()), 1.0, atol=1e-12)


def test_rank1_separable_tensor_reconstructs_with_bond1():
    rng = np.random.default_rng(0)
    a = _as_prob_tensor(rng.random(4))
    b = _as_prob_tensor(rng.random(3))
    c = _as_prob_tensor(rng.random(2))
    x = _as_prob_tensor(np.einsum("i,j,k->ijk", a, b, c))

    cores = tt_svd_compress(x, max_bond=1)
    y = _as_prob_tensor(tt_reconstruct(cores))
    assert np.allclose(y, x, rtol=0.0, atol=1e-10)


def test_reconstruction_error_bounded_and_improves_with_bond():
    rng = np.random.default_rng(1)
    x = _as_prob_tensor(rng.random((3, 4, 5)))

    e = []
    for b in [1, 2, 3, 10]:
        cores = tt_svd_compress(x, max_bond=b)
        y = tt_reconstruct(cores)
        err = _fro(x - y)
        e.append(err)

    # Monotone non-increasing is typical, but tolerate tiny numerical jitter.
    assert e[1] <= e[0] + 1e-10
    assert e[2] <= e[1] + 1e-10
    assert e[3] <= e[2] + 1e-10

    # Worst-case bound: TT-SVD truncation shouldn't increase beyond baseline norm.
    assert e[0] <= _fro(x) + 1e-12


def test_correlated_tensor_improves_with_larger_bond():
    # Construct a correlated distribution P(i,j,k) ~ exp(-|i-j| - |j-k|)
    i = np.arange(5)[:, None, None]
    j = np.arange(5)[None, :, None]
    k = np.arange(5)[None, None, :]
    x = np.exp(-np.abs(i - j) - np.abs(j - k))
    x = _as_prob_tensor(x)

    y1 = tt_reconstruct(tt_svd_compress(x, max_bond=1))
    y3 = tt_reconstruct(tt_svd_compress(x, max_bond=3))
    y10 = tt_reconstruct(tt_svd_compress(x, max_bond=10))

    e1 = _fro(x - y1)
    e3 = _fro(x - y3)
    e10 = _fro(x - y10)
    assert e3 <= e1 + 1e-10
    assert e10 <= e3 + 1e-10


def test_probability_tensor_stays_finite_and_reasonable_after_reconstruct():
    rng = np.random.default_rng(2)
    x = _as_prob_tensor(rng.random((2, 3, 4)))
    y = tt_reconstruct(tt_svd_compress(x, max_bond=2))
    assert np.isfinite(y).all()
    # TT-SVD does not enforce non-negativity; allow tiny negative due to SVD.
    assert y.min() >= -1e-10


def test_reconstruct_rejects_rank_mismatch():
    # First core left rank must be 1
    bad = [np.zeros((2, 3, 1))]
    with pytest.raises(ValueError):
        tt_reconstruct(bad)

    # Rank mismatch between adjacent cores
    cores = [
        np.zeros((1, 2, 3)),
        np.zeros((4, 2, 1)),
    ]
    with pytest.raises(ValueError):
        tt_reconstruct(cores)

    # Last right rank must be 1
    cores2 = [
        np.zeros((1, 2, 3)),
        np.zeros((3, 2, 2)),
    ]
    with pytest.raises(ValueError):
        tt_reconstruct(cores2)


def test_marginal_matches_dense_sum_for_small_tensor():
    rng = np.random.default_rng(3)
    x = _as_prob_tensor(rng.random((2, 3, 4)))
    cores = tt_svd_compress(x, max_bond=2)

    marg = tt_marginal(cores, axes_kept=[1])
    assert marg.axes_kept == (1,)
    # The TT representation may be lossy for small max_bond; compare to the TT-reconstructed
    # dense tensor rather than the original.
    x_hat = tt_reconstruct(cores)
    assert np.allclose(marg.tensor, x_hat.sum(axis=(0, 2)), rtol=0.0, atol=1e-12)


def test_marginal_empty_axes_returns_total_mass():
    rng = np.random.default_rng(4)
    x = _as_prob_tensor(rng.random((2, 2, 2)))
    cores = tt_svd_compress(x, max_bond=2)
    marg = tt_marginal(cores, axes_kept=[])
    assert marg.axes_kept == ()
    assert np.isclose(float(marg.tensor), 1.0, atol=1e-8)

