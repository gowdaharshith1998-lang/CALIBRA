"""KalshiBench scorer — calibration metrics.

- Expected Calibration Error (ECE) over fixed probability bins.
- Brier score.
- Bootstrap confidence intervals for mean metrics.
"""

from __future__ import annotations

from dataclasses import dataclass


def brier_score(predictions: list[float], outcomes: list[int]) -> float:
    if len(predictions) != len(outcomes):
        raise ValueError("predictions and outcomes must be same length")
    if not predictions:
        return 0.0
    s = 0.0
    for p, y in zip(predictions, outcomes, strict=False):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"probability out of range: {p}")
        if y not in (0, 1):
            raise ValueError(f"outcome must be 0/1: {y}")
        d = p - float(y)
        s += d * d
    return s / len(predictions)


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    avg_confidence: float
    accuracy: float


def reliability_bins(
    predictions: list[float],
    outcomes: list[int],
    *,
    n_bins: int = 10,
) -> list[ReliabilityBin]:
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")
    if len(predictions) != len(outcomes):
        raise ValueError("predictions and outcomes must be same length")

    # Bins: [0,1/n), ... , [(n-1)/n,1]
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(predictions, outcomes, strict=False):
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"probability out of range: {p}")
        if y not in (0, 1):
            raise ValueError(f"outcome must be 0/1: {y}")
        idx = min(int(p * n_bins), n_bins - 1)  # p=1.0 goes to last bin
        bins[idx].append((p, y))

    out: list[ReliabilityBin] = []
    for i, items in enumerate(bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        if not items:
            out.append(ReliabilityBin(lo=lo, hi=hi, count=0, avg_confidence=0.0, accuracy=0.0))
            continue
        avg_c = sum(p for p, _ in items) / len(items)
        acc = sum(y for _, y in items) / len(items)
        out.append(
            ReliabilityBin(lo=lo, hi=hi, count=len(items), avg_confidence=avg_c, accuracy=acc)
        )
    return out


def expected_calibration_error(
    predictions: list[float],
    outcomes: list[int],
    *,
    n_bins: int = 10,
) -> float:
    """ECE = Σ_k (|B_k|/n) * |acc(B_k) - conf(B_k)|."""
    bins = reliability_bins(predictions, outcomes, n_bins=n_bins)
    n = len(predictions)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in bins:
        if b.count == 0:
            continue
        w = b.count / n
        ece += w * abs(b.accuracy - b.avg_confidence)
    # ECE should be in [0,1]
    if ece < 0.0:
        ece = 0.0
    if ece > 1.0:
        ece = 1.0
    return ece


def bootstrap_ci(
    values: list[float],
    *,
    n: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    import random

    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(values)
    means: list[float] = []
    for _ in range(n):
        m = sum(values[rng.randint(0, k - 1)] for _ in range(k)) / k
        means.append(m)
    means.sort()
    lo = means[max(0, int(alpha / 2 * n))]
    hi = means[min(n - 1, int((1 - alpha / 2) * n))]
    return (lo, hi)


def bootstrap_metric_ci(
    predictions: list[float],
    outcomes: list[int],
    metric: callable,
    *,
    n: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI for a metric(predictions, outcomes) computed over pairs."""
    import random

    if len(predictions) != len(outcomes):
        raise ValueError("predictions and outcomes must be same length")
    k = len(predictions)
    if k == 0:
        return (0.0, 0.0, 0.0)
    base = float(metric(predictions, outcomes))
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n):
        ps: list[float] = []
        ys: list[int] = []
        for _j in range(k):
            idx = rng.randint(0, k - 1)
            ps.append(predictions[idx])
            ys.append(outcomes[idx])
        vals.append(float(metric(ps, ys)))
    vals.sort()
    lo = vals[max(0, int(alpha / 2 * n))]
    hi = vals[min(n - 1, int((1 - alpha / 2) * n))]
    return (base, lo, hi)
