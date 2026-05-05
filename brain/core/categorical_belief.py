"""
Categorical belief — Dirichlet-distributed belief over discrete categories.

Where Belief (Gaussian) handles continuous values, CategoricalBelief handles
discrete options: country capitals, names, colors, topics, yes/no answers.

Internal representation:
  - A dict {category: alpha} where alpha is a Dirichlet pseudo-count.
  - Probability of category c = alpha[c] / sum(alpha.values())
  - Total alpha = "concentration" — high total = confident, low = uncertain.

Operations match Belief's interface:
  - update(category, evidence_weight): increment that category's alpha
  - surprise(observation): -log P(observation) — high if unexpected
  - decay(rate): shrink all alphas (forgetting)
  - predict(): return (most_likely_category, probability)
  - confidence(): 0-1 score based on entropy
  - is_uncertain(threshold): True if confidence below threshold

Math reference: Dirichlet-Categorical conjugacy. Standard active inference.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Iterable
import math
import time

from brain.core.belief import MatchOutcome, DECAY_MIN, DECAY_MAX


# Numerical floor for alphas — never let any go fully to zero
ALPHA_FLOOR = 1e-6

# Default prior alpha for new categories — small, expressing uncertainty
DEFAULT_PRIOR_ALPHA = 1.0


@dataclass(slots=True)
class CategoricalBelief:
    """A belief over discrete categories, parameterized as a Dirichlet."""
    
    name: str
    alphas: dict[str, float] = field(default_factory=dict)
    last_update: float = field(default_factory=time.time)
    n_updates: int = 0
    # Prior snapshot — captured at construction. Used for textbook
    # variational free energy: F = KL(posterior || prior) - accuracy.
    prior_alphas: dict[str, float] = field(default_factory=dict)
    # Rolling sum of log p(evidence_i | state_i) over all updates.
    # Used as the accuracy term in F. Skips infinite log-likelihoods
    # (unknown categories) to avoid corrupting the stat.
    log_likelihood_sum: float = 0.0
    # Phase 4b.0: per-belief evidence log for joint_log_likelihood().
    # Each entry is the category string passed to update().
    evidence_log: list = field(default_factory=list)
    # Phase 4c.1: reliability tracking
    n_confirmed: int = 0
    n_contradicted: int = 0
    merged_from: Optional[list[str]] = field(default=None, repr=False)

    def __post_init__(self):
        # Normalize any negative alphas to floor
        for cat in self.alphas:
            if self.alphas[cat] < ALPHA_FLOOR:
                self.alphas[cat] = ALPHA_FLOOR
        # Snapshot the prior on first construction.
        # If prior_alphas was passed in (e.g. from persistence), keep it.
        # Otherwise, snapshot whatever alphas we have right now.
        if not self.prior_alphas:
            self.prior_alphas = dict(self.alphas)
    
    def _ensure_category(self, category: str) -> None:
        """Create the category if it doesn't exist yet, with prior alpha."""
        if category not in self.alphas:
            self.alphas[category] = DEFAULT_PRIOR_ALPHA
    
    def total_alpha(self) -> float:
        """Sum of all alphas. High = confident, low = uncertain."""
        if not self.alphas:
            return 0.0
        return sum(self.alphas.values())
    
    def probabilities(self) -> dict[str, float]:
        """Return current probability distribution over all categories."""
        total = self.total_alpha()
        if total <= 0:
            return {cat: 0.0 for cat in self.alphas}
        return {cat: alpha / total for cat, alpha in self.alphas.items()}
    
    def update(self, category: str, evidence_weight: float = 1.0) -> float:
        """
        Bayesian update: add evidence_weight to the alpha of `category`.
        Returns surprise (free energy contribution) of this evidence.
        
        evidence_weight=1.0 represents a single confident observation.
        evidence_weight=10.0 represents very strong evidence.
        evidence_weight=0.1 represents weak/uncertain evidence.
        """
        if evidence_weight < 0:
            raise ValueError(f"evidence_weight must be >= 0, got {evidence_weight}")

        # Phase 4c.2: classify outcome BEFORE _ensure_category mutates alphas
        # so the rare-category check sees the true pre-update state.
        outcome = self._pre_update_evaluate(category)
        if outcome == MatchOutcome.CONFIRMING:
            self.confirm()
        elif outcome == MatchOutcome.CONTRADICTING:
            self.contradict()

        self._ensure_category(category)

        # Compute surprise BEFORE updating
        surprise_value = self.surprise(category)
        
        # Track log-likelihood for the accuracy term in textbook free energy.
        # surprise() returns -log p, so log p = -surprise. Skip infinities
        # (unknown categories) to avoid corrupting the rolling stat.
        if math.isfinite(surprise_value):
            self.log_likelihood_sum += -surprise_value
        
        # Dirichlet update — just add to the alpha
        self.alphas[category] += evidence_weight
        self.last_update = time.time()
        # Phase 4b.0: log raw evidence for joint_log_likelihood().
        self.evidence_log.append(category)
        self.n_updates += 1
        
        return surprise_value
    
    def surprise(self, observation: str) -> float:
        """
        -log P(observation): how surprising is this category right now?
        
        Categories with low probability produce high surprise.
        Unknown categories (never seen before) produce maximum surprise.
        """
        total = self.total_alpha()
        if total <= 0 or observation not in self.alphas:
            # Maximum surprise — we have no information about this category
            return float('inf') if observation not in self.alphas else 0.0
        
        prob = self.alphas[observation] / total
        if prob <= 0:
            return float('inf')
        return -math.log(prob)
    
    def decay(self, rate: float = 0.99) -> None:
        """
        Decay all alphas — forgetting. Categories slowly equalize over time.
        """
        if not 0 < rate <= 1:
            raise ValueError(f"decay rate must be in (0, 1], got {rate}")
        for cat in self.alphas:
            self.alphas[cat] = max(ALPHA_FLOOR, self.alphas[cat] * rate)
    
    def predict(self) -> tuple[Optional[str], float]:
        """
        Return (most_likely_category, its_probability).
        Returns (None, 0.0) if no categories yet.
        """
        if not self.alphas:
            return (None, 0.0)
        
        probs = self.probabilities()
        best_cat = max(probs, key=probs.get)
        return (best_cat, probs[best_cat])
    
    def entropy(self) -> float:
        """
        Shannon entropy of the current distribution.
        High entropy = uncertain (close to uniform).
        Low entropy = confident (concentrated on one category).
        """
        probs = self.probabilities()
        if not probs:
            return 0.0
        h = 0.0
        for p in probs.values():
            if p > 0:
                h -= p * math.log(p)
        return h
    
    def confidence(self) -> float:
        """
        0-1 confidence score blending sample size with distribution concentration.
        
        Two components:
          sample_factor = n_updates / (n_updates + 2) — saturating curve.
                          0 updates → 0.0, 2 updates → 0.5, 10 updates → 0.83.
          concentration = 1 - (entropy / max_entropy) — peakedness measure.
                          Uniform → 0, fully concentrated → 1.
        
        Combined: sample_factor + 0.2 * concentration, clipped to [0, 1].
        
        Stage 5c rationale: the previous entropy-only formula returned
        confidence < 0.3 for any weakly-evidenced multi-category belief
        even when several observations agreed, collapsing to UNKNOWN
        in the calibration layer. Incorporating n_updates lets weak-but-
        existent evidence land in UNCERTAIN territory where it belongs.
        """
        if self.n_updates == 0:
            return 0.0
        
        sample_factor = self.n_updates / (self.n_updates + 2)
        
        if not self.alphas or len(self.alphas) <= 1:
            return min(1.0, sample_factor)
        
        max_entropy = math.log(len(self.alphas))
        if max_entropy <= 0:
            concentration = 1.0
        else:
            concentration = max(0.0, 1.0 - self.entropy() / max_entropy)
        
        return max(0.0, min(1.0, sample_factor + 0.2 * concentration))
    
    def is_uncertain(self, threshold: float = 0.5) -> bool:
        """True if confidence is below threshold."""
        return self.confidence() < threshold
    
    def top_k(self, k: int = 3) -> list[tuple[str, float]]:
        """Return top-k categories by probability, descending."""
        probs = self.probabilities()
        sorted_cats = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        return sorted_cats[:k]
    
    def __repr__(self) -> str:
        if not self.alphas:
            return f"CategoricalBelief({self.name!r}: empty, n={self.n_updates})"
        
        top = self.top_k(3)
        top_str = ", ".join(f"{c}={p:.2f}" for c, p in top)
        conf = self.confidence()
        return (
            f"CategoricalBelief({self.name!r}: "
            f"[{top_str}], confidence={conf:.2f}, n={self.n_updates})"
        )

    # Phase 4c.1 — reliability tracking methods
    def reliability(self) -> float:
        """Laplace-smoothed Bernoulli rate of historical correctness."""
        return (self.n_confirmed + 1) / (self.n_confirmed + self.n_contradicted + 2)

    def confirm(self) -> None:
        """Record a confirmation. Increments n_confirmed."""
        self.n_confirmed += 1

    def contradict(self) -> None:
        """Record a contradiction. Increments n_contradicted."""
        self.n_contradicted += 1

    # Phase 4f — per-belief volatility-driven decay rate
    @property
    def volatility(self) -> float:
        """Volatility in [0, 1] derived from confirm/contradict track record.
        Default 0.5 if no track record yet."""
        total = self.n_confirmed + self.n_contradicted
        if total == 0:
            return 0.5
        return self.n_contradicted / total

    @property
    def decay_rate(self) -> float:
        """Per-unit-time effective decay rate in [DECAY_MIN, DECAY_MAX]."""
        return DECAY_MIN + (DECAY_MAX - DECAY_MIN) * self.volatility

    # Phase 4c.2 — auto-detect outcome classification
    def _pre_update_evaluate(self, category: str) -> MatchOutcome:
        """Classify how the incoming category lines up with the current
        distribution BEFORE any state mutation.

        Fresh belief (n_updates == 0): NEUTRAL — no prior to confirm against.
        Never-before-seen category on a non-fresh belief: CONTRADICTING
        (probability 0 < 1/(2N) trivially).
        Otherwise: CONFIRMING if category is the current mode, CONTRADICTING
        if its probability is below 1/(2 * n_categories), else NEUTRAL.

        Mode ties resolved deterministically by max() — first key wins,
        matching predict()'s existing behavior.
        """
        if self.n_updates == 0:
            return MatchOutcome.NEUTRAL
        n_categories = len(self.alphas)
        if n_categories == 0:
            return MatchOutcome.NEUTRAL
        if category not in self.alphas:
            return MatchOutcome.CONTRADICTING
        probs = self.probabilities()
        mode_cat = max(probs, key=probs.get)
        if category == mode_cat:
            return MatchOutcome.CONFIRMING
        if probs[category] < 1.0 / (2.0 * n_categories):
            return MatchOutcome.CONTRADICTING
        return MatchOutcome.NEUTRAL
