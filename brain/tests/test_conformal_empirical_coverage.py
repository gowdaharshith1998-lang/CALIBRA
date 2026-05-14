import pytest

from brain.core.calibration import Calibrator
from brain.core.conformal import load_holdout


def test_empirical_coverage_matches_alpha():
    """
    The holdout confidence values are a documented proxy derived from raw
    LoCoMo answer fields, not true model posterior confidences. This test
    checks that the wired conformal gate lands in the expected empirical band
    on that proxy dataset rather than claiming a stronger guarantee.
    """
    calibrator = Calibrator(alpha=0.1)
    holdout = load_holdout()
    if not holdout:
        pytest.skip("No holdout file present")

    correct_total = 0
    correct_kept = 0
    for row in holdout:
        if not row.get("is_correct"):
            continue
        correct_total += 1
        if float(row["confidence"]) >= calibrator.conformal_threshold:
            correct_kept += 1

    coverage = correct_kept / correct_total if correct_total else 0.0
    assert 0.86 <= coverage <= 0.94, (
        f"Empirical coverage {coverage:.3f} outside [0.86, 0.94] for alpha=0.1"
    )
