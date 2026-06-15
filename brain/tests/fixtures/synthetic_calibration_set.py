"""Synthetic calibration fixtures for Phase 4e conformal prediction tests.

THIS IS A SYNTHETIC FIXTURE FOR UNIT TESTS ONLY. It is NOT a research-grade
calibration dataset. Real calibration requires collecting Calibra outputs on
a held-out portion of LoCoMo (or a comparable benchmark), with ground-truth
correctness labels. See Phase 4e.real_calibration (TBD) for the production
path.

The numbers below are hand-tuned to produce a plausible distribution of
(confidence, correct) pairs that exercises all branches of the conformal
pipeline. They have NO statistical meaning beyond unit testing.
"""

from brain.core.conformal import CalibrationExample


def make_synthetic_calibration_set() -> list[CalibrationExample]:
    """Return ~50 synthetic (confidence, correct) examples.

    Designed so that:
      - ~80% of correct examples have confidence > 0.6
      - ~40% of incorrect examples have confidence > 0.6 (overconfidence)
      - The distribution covers the full [0, 1] range
    """
    examples: list[CalibrationExample] = []

    # Correct, high-confidence (KNOW-like) — 25
    high_conf_correct = [
        0.95,
        0.93,
        0.92,
        0.90,
        0.88,
        0.87,
        0.86,
        0.85,
        0.84,
        0.83,
        0.81,
        0.80,
        0.78,
        0.77,
        0.75,
        0.74,
        0.73,
        0.72,
        0.70,
        0.68,
        0.66,
        0.65,
        0.62,
        0.61,
        0.60,
    ]
    for c in high_conf_correct:
        examples.append(CalibrationExample(confidence=c, correct=True, label="hc_correct"))

    # Correct, low/mid-confidence (UNCERTAIN-correct) — 8
    for c in [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]:
        examples.append(CalibrationExample(confidence=c, correct=True, label="lc_correct"))

    # Incorrect, high-confidence (over-confident wrong) — 8
    for c in [0.91, 0.85, 0.80, 0.74, 0.70, 0.65, 0.62, 0.60]:
        examples.append(CalibrationExample(confidence=c, correct=False, label="hc_wrong"))

    # Incorrect, low-confidence (well-calibrated UNKNOWN) — 9
    for c in [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.20, 0.10, 0.05]:
        examples.append(CalibrationExample(confidence=c, correct=False, label="lc_wrong"))

    return examples


def make_synthetic_test_set() -> list[CalibrationExample]:
    """A second small held-out set for coverage_on() tests."""
    return [
        CalibrationExample(confidence=0.92, correct=True),
        CalibrationExample(confidence=0.85, correct=True),
        CalibrationExample(confidence=0.80, correct=True),
        CalibrationExample(confidence=0.75, correct=True),
        CalibrationExample(confidence=0.65, correct=True),
        CalibrationExample(confidence=0.60, correct=True),
        CalibrationExample(confidence=0.55, correct=False),
        CalibrationExample(confidence=0.40, correct=False),
        CalibrationExample(confidence=0.30, correct=False),
        CalibrationExample(confidence=0.10, correct=False),
    ]
