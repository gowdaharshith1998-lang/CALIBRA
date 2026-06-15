import math

import numpy as np

from brain.topology import compute_persistence
from brain.topology.unknown import UnknownStatus, measure_unknown


def _circle_points(
    n: int = 16, radius: float = 1.0, noise: float = 0.0, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    pts = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1)
    if noise > 0:
        pts = pts + rng.normal(scale=noise, size=pts.shape)
    return pts


def _line_points(n: int = 16, span: float = 2.0) -> np.ndarray:
    xs = np.linspace(-span / 2.0, span / 2.0, n)
    return np.stack([xs, np.zeros_like(xs)], axis=1)


def _max_h1_persistence(diagrams: dict[int, np.ndarray]) -> float:
    h1 = diagrams.get(1, np.zeros((0, 2), dtype=float))
    if not h1.size:
        return 0.0
    pers = np.where(np.isfinite(h1[:, 1]), h1[:, 1] - h1[:, 0], np.inf)
    return float(np.max(pers))


def test_persistence_circle_has_h1_numpy_backend():
    pts = _circle_points(n=18, radius=1.0, noise=0.00)
    diags = compute_persistence(pts, max_dim=1, backend="numpy")
    assert 1 in diags
    assert _max_h1_persistence(diags) > 0.10


def test_persistence_line_has_no_h1_numpy_backend():
    pts = _line_points(n=18, span=2.0)
    diags = compute_persistence(pts, max_dim=1, backend="numpy")
    assert _max_h1_persistence(diags) < 0.05


def test_persistence_cluster_has_no_h1_numpy_backend():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(18, 2), scale=0.05)
    diags = compute_persistence(pts, max_dim=1, backend="numpy")
    assert _max_h1_persistence(diags) < 0.05


def test_persistence_returns_h0_and_h1_keys():
    pts = _circle_points(n=10)
    diags = compute_persistence(pts, max_dim=1, backend="numpy")
    assert set(diags.keys()) == {0, 1}
    assert diags[0].shape[1] == 2
    assert diags[1].shape[1] == 2


def test_persistence_h0_has_infinite_class():
    pts = _line_points(n=8)
    diags = compute_persistence(pts, max_dim=1, backend="numpy")
    h0 = diags[0]
    assert h0.size
    assert np.isinf(h0[:, 1]).any()


def test_persistence_invalid_points_shape_raises():
    with pytest.raises(ValueError):
        compute_persistence(np.array([1.0, 2.0, 3.0]), backend="numpy")  # type: ignore[arg-type]


def test_measure_unknown_known_when_close():
    B = np.vstack([_circle_points(n=8), _line_points(n=8)])
    q = B[0] + 1e-6
    rep = measure_unknown(
        q, B, known_distance=1e-3, uncertain_distance=1e-2, persistence_backend="numpy"
    )
    assert rep.status == UnknownStatus.KNOWN


def test_measure_unknown_uncertain_when_mid_distance():
    B = _line_points(n=20, span=2.0)
    q = np.array([0.0, 0.5])
    rep = measure_unknown(
        q, B, known_distance=0.2, uncertain_distance=0.8, persistence_backend="numpy"
    )
    assert rep.status == UnknownStatus.UNCERTAIN


def test_measure_unknown_structural_when_far_and_cycle_present():
    B = _circle_points(n=24, radius=1.0)
    q = np.array([5.0, 5.0])
    rep = measure_unknown(
        q,
        B,
        k=24,
        known_distance=0.2,
        uncertain_distance=0.4,
        cycle_persistence_threshold=0.10,
        persistence_backend="numpy",
    )
    assert rep.status == UnknownStatus.UNKNOWN_STRUCTURAL
    assert rep.has_persistent_cycle is True
    assert rep.cycle_max_persistence >= 0.10


def test_measure_unknown_far_but_no_cycle_remains_uncertain():
    B = _line_points(n=24, span=2.0)
    q = np.array([5.0, 5.0])
    rep = measure_unknown(
        q,
        B,
        k=24,
        known_distance=0.2,
        uncertain_distance=0.4,
        cycle_persistence_threshold=0.10,
        persistence_backend="numpy",
    )
    assert rep.status == UnknownStatus.UNCERTAIN
    assert rep.has_persistent_cycle is False


def test_gudhi_backend_if_available_smoke():
    # If gudhi is installed, the gudhi backend should run and still find an H1
    # feature on a circle. If not installed, skip.
    try:
        import gudhi  # noqa: F401
    except Exception:
        return
    pts = _circle_points(n=16)
    diags = compute_persistence(pts, max_dim=1, backend="gudhi")
    assert _max_h1_persistence(diags) > 0.10


import pytest  # isort: skip
