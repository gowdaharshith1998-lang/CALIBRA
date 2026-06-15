"""
Online Beta posterior updates for binary feedback.

We treat confirm/contradict outcomes as Bernoulli trials and maintain a Beta
posterior over the underlying success probability. This is a standard
conjugate update:

- prior:    Beta(alpha, beta)
- observe:  confirmed=True  -> alpha += 1
            confirmed=False -> beta  += 1

Reference:
- Kevin P. Murphy (2012). *Machine Learning: A Probabilistic Perspective*,
  chapter on conjugate priors (Beta–Bernoulli / Beta–Binomial).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BetaPosterior:
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError(
                f"alpha and beta must be > 0, got alpha={self.alpha}, beta={self.beta}"
            )

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        s = self.alpha + self.beta
        return (self.alpha * self.beta) / (s * s * (s + 1))


def update(prior: BetaPosterior, *, confirmed: bool) -> BetaPosterior:
    """Conjugate Beta update for a single observation."""
    if confirmed:
        return BetaPosterior(prior.alpha + 1.0, prior.beta)
    return BetaPosterior(prior.alpha, prior.beta + 1.0)


def update_many(prior: BetaPosterior, *, n_confirmed: int, n_contradicted: int) -> BetaPosterior:
    """Batch conjugate update for multiple observations."""
    if n_confirmed < 0 or n_contradicted < 0:
        raise ValueError("n_confirmed and n_contradicted must be >= 0")
    return BetaPosterior(prior.alpha + float(n_confirmed), prior.beta + float(n_contradicted))
