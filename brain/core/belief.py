"""
Belief atom — the foundational unit of the active-inference brain.

A belief is a Gaussian distribution over a value, parameterized by mean (mu)
and precision (tau = 1/variance). High precision = high certainty.

Operations:
  - update(evidence_value, evidence_precision): Bayesian update on new evidence
  - surprise(observation): negative log probability (free energy contribution)
  - decay(rate): precision decays toward zero over time (forgetting)
  - predict(): return current best guess + uncertainty interval
  - confidence(): return a 0-1 score of how certain the belief is

The math here is straight out of standard active-inference / Bayesian Brain
literature. Friston (2010), the Free Energy Principle.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import math
import time


# Numerical floor — precision below this is treated as "no information"
EPSILON = 1e-9


@dataclass
class Belief:
    """A single belief: a Gaussian over a continuous-valued concept."""
    
    name: str                          # what this belief is about, e.g. "user_age"
    mu: float = 0.0                    # current best estimate
    tau: float = EPSILON               # precision (1/variance). Low = uncertain.
    last_update: float = field(default_factory=time.time)
    n_updates: int = 0                 # how many evidence updates received
    # Prior snapshot — captured at construction. Used for textbook
    # variational free energy: F = KL(posterior || prior) - accuracy.
    prior_mu: float = 0.0
    prior_tau: float = EPSILON
    # Rolling sum of log p(evidence_i | state_i) over all updates.
    # Used as the accuracy term: average log-likelihood of evidence.
    log_likelihood_sum: float = 0.0
    
    def update(self, evidence_value: float, evidence_precision: float) -> float:
        """
        Bayesian update from new evidence.
        Returns the surprise (free energy contribution) of this evidence.
        
        Math:
            new_tau = old_tau + evidence_tau
            new_mu  = (old_tau * old_mu + evidence_tau * evidence_value) / new_tau
        
        High-precision evidence dominates. Low-precision evidence barely moves the belief.
        """
        if evidence_precision < 0:
            raise ValueError(f"evidence_precision must be >= 0, got {evidence_precision}")
        
        # Compute surprise BEFORE the update (how surprising was this observation?)
        surprise_value = self.surprise(evidence_value)
        
        # Track log-likelihood for the accuracy term in textbook free energy.
        # surprise() returns negative log-likelihood, so log p = -surprise.
        # Skip if belief has no information (tau too small) — surprise is 0
        # by convention there, which would underweight informative updates.
        if self.tau >= EPSILON:
            self.log_likelihood_sum += -surprise_value
        
        # Bayesian update
        new_tau = self.tau + evidence_precision
        new_mu = (self.tau * self.mu + evidence_precision * evidence_value) / new_tau
        
        self.mu = new_mu
        self.tau = new_tau
        self.last_update = time.time()
        self.n_updates += 1
        
        return surprise_value
    
    def surprise(self, observation: float) -> float:
        """
        Free energy contribution: -log P(observation | belief).
        
        For a Gaussian: surprise = 0.5 * tau * (obs - mu)^2 - 0.5 * log(tau / 2*pi)
        
        Higher surprise = observation was less expected.
        Surprise is the learning signal in active inference.
        """
        if self.tau < EPSILON:
            # Belief has no information; everything is equally surprising/unsurprising.
            return 0.0
        
        prediction_error = observation - self.mu
        squared_error = prediction_error ** 2
        # The full Gaussian surprise; we keep the log term for proper free energy.
        return 0.5 * self.tau * squared_error - 0.5 * math.log(self.tau / (2 * math.pi))
    
    def decay(self, rate: float = 0.99) -> None:
        """
        Decay precision over time — uncertainty grows when not reinforced.
        
        rate=0.99 means precision drops by 1% per call.
        Real brains do this; memories fade unless reinforced.
        """
        if not 0 < rate <= 1:
            raise ValueError(f"decay rate must be in (0, 1], got {rate}")
        self.tau = max(EPSILON, self.tau * rate)
    
    def predict(self) -> tuple[float, float]:
        """
        Return (best_estimate, uncertainty_one_sigma).
        
        Brain's current best guess plus how uncertain it is.
        """
        if self.tau < EPSILON:
            return (self.mu, float('inf'))
        sigma = 1.0 / math.sqrt(self.tau)
        return (self.mu, sigma)
    
    def confidence(self) -> float:
        """
        Return a 0-1 score of how confident the belief is.
        
        This is for human-interpretable reporting (e.g. "I'm 0.8 sure of this").
        Maps precision to (0, 1) via tau / (tau + 1).
        Easy interpretation: tau=1 → confidence=0.5. tau=10 → confidence=0.91.
        """
        return self.tau / (self.tau + 1.0)
    
    def is_uncertain(self, threshold: float = 0.5) -> bool:
        """
        Returns True if confidence is below threshold.
        Used by the curiosity engine to decide what the brain should ask about.
        """
        return self.confidence() < threshold
    
    def __repr__(self) -> str:
        mu, sigma = self.predict()
        conf = self.confidence()
        return (
            f"Belief({self.name!r}: μ={mu:.3f} ± {sigma:.3f}, "
            f"confidence={conf:.2f}, n={self.n_updates})"
        )
