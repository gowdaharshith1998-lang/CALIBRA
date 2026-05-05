import sys
from pathlib import Path

# Some environments run pytest with an import mode that doesn't include repo root.
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.kalshi.scorer import expected_calibration_error, reliability_bins


def test_ece_perfect_calibration():
    preds = [0.0, 1.0, 0.0, 1.0]
    ys = [0, 1, 0, 1]
    assert expected_calibration_error(preds, ys, n_bins=10) == 0.0


def test_ece_total_overconfidence():
    preds = [1.0] * 10
    ys = [1] * 5 + [0] * 5
    ece = expected_calibration_error(preds, ys, n_bins=10)
    assert ece > 0.4


def test_ece_total_underconfidence():
    preds = [0.0] * 10
    ys = [1] * 5 + [0] * 5
    ece = expected_calibration_error(preds, ys, n_bins=10)
    assert ece > 0.4


def test_ece_bin_assignment():
    preds = [0.0, 0.09, 0.1, 0.11, 0.99, 1.0]
    ys = [0, 0, 0, 0, 1, 1]
    bins = reliability_bins(preds, ys, n_bins=10)
    assert bins[0].count == 2   # [0.0, 0.1)
    assert bins[1].count == 2   # [0.1, 0.2)
    assert bins[9].count == 2   # [0.9, 1.0]


def test_ece_handles_empty_bins():
    preds = [0.05, 0.95]
    ys = [0, 1]
    bins = reliability_bins(preds, ys, n_bins=10)
    assert len(bins) == 10
    assert sum(b.count for b in bins) == 2
    assert any(b.count == 0 for b in bins)


def test_ece_normalized_to_0_1():
    preds = [0.2, 0.8, 0.6, 0.4]
    ys = [0, 1, 0, 1]
    ece = expected_calibration_error(preds, ys, n_bins=10)
    assert 0.0 <= ece <= 1.0

