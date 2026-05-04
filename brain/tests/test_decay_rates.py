"""Phase 4f — per-belief volatility-driven decay rates.

Tests volatility and decay_rate properties on Belief, CategoricalBelief,
OpenCategoricalBelief.
"""

import pytest

from brain.core.belief import Belief, DECAY_MIN, DECAY_MAX
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief


def test_volatility_zero_for_no_track_record_default():
    b = Belief(name="x")
    assert b.volatility == 0.5


def test_volatility_zero_for_only_confirms():
    b = Belief(name="x")
    for _ in range(10):
        b.confirm()
    assert b.volatility == 0.0


def test_volatility_one_for_only_contradicts():
    b = Belief(name="x")
    for _ in range(10):
        b.contradict()
    assert b.volatility == 1.0


def test_volatility_half_for_balanced():
    b = Belief(name="x")
    for _ in range(5):
        b.confirm()
        b.contradict()
    assert b.volatility == 0.5


def test_decay_rate_in_bounds():
    b = Belief(name="x")
    for n_c, n_x in [(0, 0), (10, 0), (0, 10), (3, 7), (50, 1)]:
        b.n_confirmed, b.n_contradicted = n_c, n_x
        assert DECAY_MIN <= b.decay_rate <= DECAY_MAX


def test_decay_rate_monotonic_in_volatility():
    a = Belief(name="a")
    a.n_confirmed, a.n_contradicted = 1, 9  # high volatility
    b = Belief(name="b")
    b.n_confirmed, b.n_contradicted = 9, 1  # low volatility
    assert a.decay_rate > b.decay_rate


def test_decay_rate_categorical():
    cb = CategoricalBelief(name="cat")
    assert cb.volatility == 0.5
    assert DECAY_MIN <= cb.decay_rate <= DECAY_MAX
    cb.n_confirmed = 8
    cb.n_contradicted = 2
    assert cb.volatility == pytest.approx(0.2)
    assert cb.decay_rate == pytest.approx(DECAY_MIN + (DECAY_MAX - DECAY_MIN) * 0.2)


def test_decay_rate_open_categorical():
    ob = OpenCategoricalBelief(name="job")
    assert ob.volatility == 0.5
    assert DECAY_MIN <= ob.decay_rate <= DECAY_MAX
    ob.n_confirmed = 4
    ob.n_contradicted = 6
    assert ob.volatility == pytest.approx(0.6)
    assert ob.decay_rate == pytest.approx(DECAY_MIN + (DECAY_MAX - DECAY_MIN) * 0.6)


def test_volatility_updates_with_auto_detect():
    """Auto-detect dispatches confirm/contradict in update(); volatility
    should shift accordingly."""
    cb = CategoricalBelief(name="capital")
    # Seed the distribution heavily on "Paris" so it becomes the mode.
    for _ in range(10):
        cb.update("Paris")
    pre = cb.volatility
    # Several updates with the mode should be auto-classified CONFIRMING,
    # incrementing n_confirmed and lowering volatility.
    for _ in range(5):
        cb.update("Paris")
    assert cb.n_confirmed > 0
    assert cb.volatility <= pre

    # Now hit it with a never-seen category — auto-detected as CONTRADICTING.
    pre_contra = cb.n_contradicted
    cb.update("Atlantis")
    assert cb.n_contradicted > pre_contra


def test_decay_rate_stable_belief_low():
    b = Belief(name="name")
    b.n_confirmed = 50
    b.n_contradicted = 1
    # 1/51 volatility ≈ 0.0196 → decay_rate very close to DECAY_MIN
    assert b.decay_rate < DECAY_MIN + 0.05 * (DECAY_MAX - DECAY_MIN)
