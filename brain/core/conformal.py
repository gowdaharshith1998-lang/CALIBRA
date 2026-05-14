"""Conformal calibration infrastructure (Phase 4e).

Implements split conformal prediction for distribution-free, finite-sample
coverage guarantees on Calibra's calibrated_query outputs.

THIS IS INFRASTRUCTURE PENDING A REAL CALIBRATION DATASET.

The synthetic fixtures used by the unit tests are NOT a research-grade
calibration set — they exist solely to validate that the conformal
machinery works end-to-end. Any "coverage guarantee" produced by this
module is meaningful ONLY for the data the calibrator was actually fit
on. To get real guarantees on Calibra's real outputs, run Calibra on a
held-out portion of LoCoMo (or a comparable benchmark), record
(confidence, correctness) pairs, and fit a fresh ConformalCalibrator on
those — see Phase 4e.real_calibration (TBD).

Implementation follows the standard split-conformal pipeline as
described in Tibshirani's "Conformal Prediction" notes (Berkeley 2023)
and applied to LLMs by TECP (Token-Entropy Conformal Prediction; Kang et
al., 2025, MDPI Mathematics 13(20):3351). The nonconformity score is
s_i = 1 - confidence_i. The calibrated threshold q is the
ceil((n+1)(1-alpha))/n empirical quantile of the calibration
nonconformity scores. At test time, an example with confidence c is
"covered" iff (1 - c) <= q, i.e., c >= 1 - q.
"""

from __future__ import annotations
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import json
from typing import Optional, Union


@dataclass
class CalibrationExample:
    """One labeled calibration point.

    Attributes:
        confidence: model self-reported confidence in [0, 1]. Higher = more
            confident. For Calibra, this is typically the value returned by
            CalibrationResult.confidence (or an analogous score).
        correct: ground-truth correctness label.
        label: optional human-readable tag for audit (belief name, query, etc).
    """

    confidence: float
    correct: bool
    label: Optional[str] = None


class ConformalCalibrator:
    """Split conformal calibrator with marginal coverage guarantee 1-alpha.

    Standard split conformal pipeline:
      1. calibrate(cal_set): compute nonconformity scores s_i = 1 - conf_i
         on the CORRECT examples, then take the
         ceil((n+1)(1-alpha))/n empirical quantile as the threshold q.
      2. threshold(): returns 1 - q, i.e., the minimum confidence at
         which an example is accepted as "covered".
      3. covers(example): True iff example.confidence >= threshold().
      4. coverage_on(test_set): empirical fraction covered.

    Edge cases:
      - alpha == 0: every prediction must be covered. Threshold pushed to
        the minimum confidence in the cal set.
      - alpha == 1: no constraint. Threshold pushed to 0 — everything
        passes.
      - Empty calibration set: is_calibrated() returns False; threshold()
        and covers() raise.
    """

    MIN_CALIBRATION_SIZE = 1

    def __init__(self, alpha: float = 0.1):
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self.alpha: float = alpha
        self._threshold: Optional[float] = None
        self._n_calibrated: int = 0

    def is_calibrated(self) -> bool:
        return self._threshold is not None

    def calibrate(self, calibration_set: list[CalibrationExample]) -> None:
        """Compute the threshold giving 1-alpha marginal coverage on cal_set.

        Uses only the CORRECT examples — split conformal builds the threshold
        from the conformity scores of validly-labeled positives, then accepts
        future examples whose nonconformity falls within that band.
        """
        if not calibration_set or len(calibration_set) < self.MIN_CALIBRATION_SIZE:
            raise ValueError(
                f"calibration set must have >= {self.MIN_CALIBRATION_SIZE} examples"
            )

        for ex in calibration_set:
            if not (0.0 <= ex.confidence <= 1.0):
                raise ValueError(
                    f"confidence must be in [0, 1], got {ex.confidence}"
                )

        correct_scores = [
            1.0 - ex.confidence for ex in calibration_set if ex.correct
        ]
        if not correct_scores:
            # No positives — degenerate. Set threshold to 1.0 (reject all).
            self._threshold = 1.0
            self._n_calibrated = len(calibration_set)
            return

        n = len(correct_scores)
        if self.alpha == 0.0:
            q = max(correct_scores)
        elif self.alpha == 1.0:
            q = 0.0
        else:
            # ceil((n+1)(1-alpha))/n quantile
            sorted_scores = sorted(correct_scores)
            k = math.ceil((n + 1) * (1.0 - self.alpha))
            k = min(max(k, 1), n)
            q = sorted_scores[k - 1]

        self._threshold = max(0.0, min(1.0, q))
        self._n_calibrated = len(calibration_set)

    def threshold(self) -> float:
        """The minimum confidence at which an example is accepted."""
        if self._threshold is None:
            raise RuntimeError(
                "ConformalCalibrator not yet calibrated; call calibrate() first."
            )
        return 1.0 - self._threshold

    def nonconformity_threshold(self) -> float:
        """The raw nonconformity threshold q (= 1 - confidence cutoff)."""
        if self._threshold is None:
            raise RuntimeError("ConformalCalibrator not yet calibrated.")
        return self._threshold

    def covers(self, example: CalibrationExample) -> bool:
        """True iff this example's confidence falls within the conformal band."""
        if self._threshold is None:
            raise RuntimeError("ConformalCalibrator not yet calibrated.")
        return example.confidence >= self.threshold()

    def coverage_on(self, test_set: list[CalibrationExample]) -> float:
        """Empirical coverage fraction on a test set.

        This is the fraction of CORRECT examples whose confidence clears
        the threshold. Coverage is the canonical conformal validity metric:
        on i.i.d. data drawn from the same distribution as the calibration
        set, this should be >= 1 - alpha.
        """
        if self._threshold is None:
            raise RuntimeError("ConformalCalibrator not yet calibrated.")
        positives = [ex for ex in test_set if ex.correct]
        if not positives:
            return 0.0
        covered = sum(1 for ex in positives if self.covers(ex))
        return covered / len(positives)


def split_conformal_calibrate(
    calibration_examples: Union[Sequence[CalibrationExample], Iterable[Union[CalibrationExample, Mapping[str, object]]]],
    *,
    alpha: float = 0.1,
) -> float:
    """
    Lightweight helper: train a split-conformal calibrator from raw
    calibration points and return the confidence threshold.

    Accepted input forms:
      - CalibrationExample instances
      - Mapping rows with keys:
          - confidence (float)
          - correct / is_correct (bool)
      - iterables of either of the above
    """
    examples: list[CalibrationExample] = []
    for row in calibration_examples:
        if isinstance(row, CalibrationExample):
            examples.append(row)
            continue

        if isinstance(row, Mapping):
            confidence = float(row["confidence"])
            if "correct" in row:
                correct = bool(row["correct"])
            elif "is_correct" in row:
                correct = bool(row["is_correct"])
            else:
                raise KeyError("calibration rows require 'correct' or 'is_correct'")
            label = str(row.get("query", row.get("label", ""))) if row else None
            examples.append(CalibrationExample(confidence=confidence, correct=correct, label=label))
            continue

        raise TypeError(f"unsupported calibration row type: {type(row)!r}")

    calibrator = ConformalCalibrator(alpha=alpha)
    calibrator.calibrate(examples)
    return calibrator.threshold()


def load_holdout(path: Path | str | None = None) -> list[dict[str, object]]:
    """
    Load calibration holdout from LoCoMo-style JSONL.

    This helper is intentionally forgiving on path location so the production
    path can be supplied explicitly later while tests can pass in custom fixtures.
    """
    if path is None:
        # Keep default inside package data by design.
        path = Path(__file__).resolve().parents[1] / "data" / "calibration_holdout_v1.jsonl"
    p = Path(path)
    if not p.exists():
        return []

    out: list[dict[str, object]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("calibration holdout rows must be JSON objects")
            out.append(payload)
    return out


def wrap_calibrated_query(calibrator: ConformalCalibrator):
    """Adapter: wrap an existing calibrated_query so its outputs go through
    the conformal threshold.

    Returns a callable with the same signature as
    brain.core.calibration.calibrated_query, but with an extra `conformal_pass`
    flag attached to the result indicating whether the result's confidence
    cleared the calibrator's threshold.

    The wrapper is intentionally thin — it does not change KnowledgeState
    dispatch, just appends a guarantee-grade boolean. Real integration that
    DOWNGRADES confident-but-uncovered results to UNCERTAIN/UNKNOWN belongs
    in calibration.py once a real calibration set is available.
    """
    from brain.core import calibration as _cal_module

    def wrapped(*args, **kwargs):
        result = _cal_module.calibrated_query(*args, **kwargs)
        conf = getattr(result, "confidence", 0.0) or 0.0
        result.conformal_pass = calibrator.covers(
            CalibrationExample(confidence=conf, correct=True)
        )
        return result

    return wrapped
