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
from enum import Enum
from typing import Optional
import math
import time


# Numerical floor — precision below this is treated as "no information"
EPSILON = 1e-9


# Phase 4c.2 — auto-detect outcomes for reliability tracking.
# Used by every belief type's _pre_update_evaluate to classify how the
# incoming observation lines up with the current belief BEFORE state
# mutation, so update()/observe() can dispatch confirm()/contradict()
# automatically without changing existing return semantics.
class MatchOutcome(Enum):
    CONFIRMING = "CONFIRMING"
    CONTRADICTING = "CONTRADICTING"
    NEUTRAL = "NEUTRAL"


# Phase 4f — per-belief volatility-driven decay rates.
# Stable beliefs (rarely contradicted) decay slowly; volatile beliefs
# (often contradicted) decay fast. See LLM-DSaR (March 2026) and
# EvoReasoner (September 2025) for motivation.
DECAY_MIN = 0.01  # very slow forgetting for stable beliefs
DECAY_MAX = 0.5   # fast forgetting for volatile beliefs


# NIG-Gaussian thresholds: surprise = -log p, so e.g. log(2.0) ≈ 0.69
# means "observation had probability >= 1/2 under the current belief"
# → strong agreement. log(20.0) ≈ 3.0 means "probability < 1/20" →
# strong contradiction.
_NIG_CONFIRM_SURPRISE_MAX = math.log(2.0)
_NIG_CONTRADICT_SURPRISE_MIN = math.log(20.0)


@dataclass(slots=True)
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
    # Phase 4b.0: per-belief evidence log for joint_log_likelihood().
    # Stores every observation passed to update(), used by BMR to
    # re-score evidence under merged-belief posteriors.
    evidence_log: list = field(default_factory=list)
    # Phase 4c.1: reliability tracking — track record of confirmations
    # vs contradictions. reliability() returns a Laplace-smoothed rate.
    # Default (0, 0) → reliability ≈ 0.5 (we don't know yet).
    n_confirmed: int = 0
    n_contradicted: int = 0
    # Optional quantum sidecar for Phase 5.15 calibration.
    # These fields are intentionally nullable so existing users do not
    # need to populate them unless the quantum path is active.
    quantum_state: object | None = None
    hamiltonian: object | None = None
    # Phase 4a.2: Normal-Inverse-Gamma conjugate parameters (optional).
    # When set (kappa > 0 AND nu > 0), update() uses the NIG conjugate
    # update which tracks uncertainty in BOTH mu AND variance.
    # When unset (defaults None), update() uses the simple precision-weighted
    # Gaussian update for backward compatibility.
    #   kappa = "pseudo-observation count" for the mean (concentration of mu)
    #   nu    = degrees of freedom for the variance estimate
    #   sigma_sq = current best estimate of the variance
    # See Murphy (2007) "Conjugate Bayesian analysis of the Gaussian
    # distribution" for the canonical reference.
    kappa: Optional[float] = None
    nu: Optional[float] = None
    sigma_sq: Optional[float] = None
    # BMR audit trail (Phase 4b); optional so slots stay closed
    merged_from: Optional[list[str]] = field(default=None, repr=False)

    def _is_niw(self) -> bool:
        """True if this belief uses Normal-Inverse-Gamma conjugate updates."""
        return (
            self.kappa is not None
            and self.nu is not None
            and self.sigma_sq is not None
            and self.kappa > 0
            and self.nu > 0
        )

    def __post_init__(self):
        # Phase 4a.2: when NIG params are set at construction, sync tau
        # from sigma_sq so predict()/surprise() return sensible values
        # before the first update() call.
        if self._is_niw():
            self.tau = 1.0 / self.sigma_sq

    def update(self, evidence_value: float, evidence_precision: float = 1.0) -> float:
        """
        Bayesian update from new evidence.
        Returns the surprise (free energy contribution) of this evidence.

        If this belief has NIG params set (kappa, nu, sigma_sq all non-None
        and positive), uses the Normal-Inverse-Gamma conjugate update which
        tracks uncertainty in BOTH the mean AND the variance.

        Otherwise uses the simple precision-weighted Gaussian update:
            new_tau = old_tau + evidence_tau
            new_mu  = (old_tau * old_mu + evidence_tau * evidence_value) / new_tau

        evidence_precision is ignored in the NIG path (NIG infers precision
        from data instead of taking it as input). It's kept in the signature
        for backward compatibility with the simple path.
        """
        if evidence_precision < 0:
            raise ValueError(f"evidence_precision must be >= 0, got {evidence_precision}")

        # Compute surprise BEFORE the update
        surprise_value = self.surprise(evidence_value)

        # Phase 4c.2: auto-detect confirm/contradict from pre-update surprise
        # before any state mutation happens.
        outcome = self._pre_update_evaluate(surprise_value)
        if outcome == MatchOutcome.CONFIRMING:
            self.confirm()
        elif outcome == MatchOutcome.CONTRADICTING:
            self.contradict()

        # Track log-likelihood for the accuracy term
        if self.tau >= EPSILON:
            self.log_likelihood_sum += -surprise_value

        if self._is_niw():
            self._update_niw(evidence_value)
        else:
            # Original simple-Gaussian update path (backward compat)
            new_tau = self.tau + evidence_precision
            new_mu = (self.tau * self.mu + evidence_precision * evidence_value) / new_tau
            self.mu = new_mu
            self.tau = new_tau

        self.last_update = time.time()
        # Phase 4b.0: log raw evidence for joint_log_likelihood().
        self.evidence_log.append(float(evidence_value))
        self.n_updates += 1
        return surprise_value

    def _update_niw(self, x: float) -> None:
        """Normal-Inverse-Gamma conjugate update for a single observation x.

        Standard update equations for NIG with prior (mu_0, kappa_0, nu_0, sigma_sq_0)
        and a single observation x:
            kappa_new   = kappa_0 + 1
            mu_new      = (kappa_0 * mu_0 + x) / kappa_new
            nu_new      = nu_0 + 1
            sigma_sq_new = (nu_0 * sigma_sq_0 + (kappa_0 / kappa_new) * (x - mu_0)^2) / nu_new

        After updating NIG params, we also update self.tau to remain consistent:
            tau = 1 / sigma_sq  (point estimate of precision from posterior variance)
        This keeps surprise() and predict() working correctly.

        Reference: Murphy (2007), "Conjugate Bayesian analysis of the Gaussian
        distribution", section 3 (Normal-Inverse-Gamma).
        """
        kappa_0 = self.kappa
        mu_0 = self.mu
        nu_0 = self.nu
        sigma_sq_0 = self.sigma_sq

        kappa_new = kappa_0 + 1.0
        mu_new = (kappa_0 * mu_0 + x) / kappa_new
        nu_new = nu_0 + 1.0
        deviation_sq = (x - mu_0) ** 2
        sigma_sq_new = (nu_0 * sigma_sq_0 + (kappa_0 / kappa_new) * deviation_sq) / nu_new

        self.mu = mu_new
        self.kappa = kappa_new
        self.nu = nu_new
        self.sigma_sq = max(EPSILON, sigma_sq_new)  # variance never goes to zero
        # Keep tau (used by surprise/predict) consistent with NIG variance estimate.
        # tau = 1/sigma_sq is the posterior point estimate of precision.
        self.tau = 1.0 / self.sigma_sq
    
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

    # Phase 4c.1 — reliability tracking methods
    def reliability(self) -> float:
        """Laplace-smoothed Bernoulli rate of historical correctness.

        Returns (n_confirmed + 1) / (n_confirmed + n_contradicted + 2).
        Range (0, 1). New beliefs default to ~0.5 (unknown track record).
        """
        return (self.n_confirmed + 1) / (self.n_confirmed + self.n_contradicted + 2)

    def confirm(self) -> None:
        """Record that this belief was queried and the answer was correct.
        Increments n_confirmed."""
        self.n_confirmed += 1

    def contradict(self) -> None:
        """Record that this belief was queried and the answer was wrong.
        Increments n_contradicted."""
        self.n_contradicted += 1

    # Phase 4f — per-belief volatility-driven decay rate
    @property
    def volatility(self) -> float:
        """Volatility in [0, 1] derived from confirm/contradict track record.

        0.0 = perfectly stable (only confirmations), 1.0 = maximum volatility
        (only contradictions). Default 0.5 if no track record yet.
        """
        total = self.n_confirmed + self.n_contradicted
        if total == 0:
            return 0.5
        return self.n_contradicted / total

    @property
    def decay_rate(self) -> float:
        """Per-unit-time effective decay rate in [DECAY_MIN, DECAY_MAX].

        Linear interpolation from volatility. Property is exposed but NOT
        yet wired into self.decay() — the existing decay() method takes a
        retention factor, not a forgetting rate. Wiring is deferred until
        a general time-based decay loop is added.
        """
        return DECAY_MIN + (DECAY_MAX - DECAY_MIN) * self.volatility

    # Phase 4c.2 — auto-detect outcome classification
    def _pre_update_evaluate(self, surprise_value: float) -> MatchOutcome:
        """Classify how the incoming observation lines up with the current
        belief BEFORE state mutation.

        Fresh belief (n_updates == 0 or tau < EPSILON): NEUTRAL — no prior
        state to be confirmed or contradicted against.
        """
        if self.n_updates == 0 or self.tau < EPSILON:
            return MatchOutcome.NEUTRAL
        if surprise_value < _NIG_CONFIRM_SURPRISE_MAX:
            return MatchOutcome.CONFIRMING
        if surprise_value > _NIG_CONTRADICT_SURPRISE_MIN:
            return MatchOutcome.CONTRADICTING
        return MatchOutcome.NEUTRAL
