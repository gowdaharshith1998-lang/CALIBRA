"""
Curiosity engine — what should the brain ask about?

Composes uncertainty queries + counterfactuals + EIG into ranked questions.
This is where the brain becomes ACTIVE — choosing what to learn rather than
passively waiting for evidence.

Three primitives:
  - Question: structured output with belief, candidates, EIG, confidence
  - generate_candidates(belief, n): plausible values for an uncertain belief
  - rank_questions(network, k): top-k most informative questions

Composes:
  - most_uncertain_beliefs (from inference.py) — find gaps
  - counterfactual_update (from counterfactual.py) — simulate "what if"
  - expected_information_gain (from counterfactual.py) — score questions
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Union, Optional
import math

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.inference import most_uncertain_beliefs
from brain.core.counterfactual import expected_information_gain


# Default number of candidate values to consider per belief
DEFAULT_N_CANDIDATES = 5

# Default sample spread for Gaussian candidates (in units of sigma)
GAUSSIAN_SAMPLE_SIGMAS = [0.0, -0.5, 0.5, -1.5, 1.5, -2.0, 2.0]

# Hypothetical evidence weight when computing EIG.
# This represents "if the user gave us a confident answer..."
DEFAULT_HYPOTHETICAL_WEIGHT = 2.0


@dataclass
class Question:
    """
    A question the brain wants to ask, with its structured rationale.
    
    Attributes:
        belief_name: which belief the question is about
        belief_type: "gaussian" or "categorical"
        candidate_values: plausible answers
        expected_information_gain: scalar score (higher = more informative)
        current_confidence: 0-1 confidence in the belief right now
        current_best_guess: brain's current best answer (None if unknown)
    """
    belief_name: str
    belief_type: str  # "gaussian" or "categorical"
    candidate_values: list
    expected_information_gain: float
    current_confidence: float
    current_best_guess: object = None
    
    def __repr__(self) -> str:
        guess = (
            f"~{self.current_best_guess:.2f}"
            if isinstance(self.current_best_guess, (int, float))
            else f"{self.current_best_guess!r}"
        )
        return (
            f"Question({self.belief_name!r}: "
            f"EIG={self.expected_information_gain:.3f}, "
            f"confidence={self.current_confidence:.2f}, "
            f"current_guess={guess})"
        )


def generate_candidates(belief, n: int = DEFAULT_N_CANDIDATES) -> list:
    """
    Generate plausible candidate values for an uncertain belief.
    
    Gaussian: sample around mu at varying sigma distances.
    Categorical: use existing categories (we don't invent unseen ones).
    
    Returns up to n candidates; may return fewer if the belief is sparse.
    """
    if n <= 0:
        return []
    
    if isinstance(belief, Belief):
        mu, sigma = belief.predict()
        # If totally uncertain (sigma=inf), pick a default spread
        if not math.isfinite(sigma) or sigma > 1e6:
            # No prior knowledge — use a wide spread around 0
            return [0.0, -10.0, 10.0, -50.0, 50.0][:n]
        
        # Sample at varying sigma distances around mu
        candidates = []
        for k in GAUSSIAN_SAMPLE_SIGMAS:
            candidates.append(mu + k * sigma)
            if len(candidates) >= n:
                break
        return candidates[:n]
    
    elif isinstance(belief, CategoricalBelief):
        if not belief.alphas:
            # No categories seen yet — return sentinel so the question
            # is still surfaced to the user. Caller (demo) renders this
            # as "any text" and any answer becomes the first category.
            return [None]
        # Return top-n existing categories by current probability
        top = belief.top_k(k=n)
        return [cat for cat, _ in top]
    
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def evaluate_question(
    belief,
    candidates: Optional[list] = None,
    hypothetical_weight: float = DEFAULT_HYPOTHETICAL_WEIGHT,
) -> Question:
    """
    Build a Question for a single belief.
    
    Computes EIG over the candidates (auto-generated if not provided)
    and packages everything into a Question.
    """
    if candidates is None:
        candidates = generate_candidates(belief)
    
    # Sentinel [None] means "completely uninformative belief" — assign a
    # high EIG since literally any answer will be informative. We use a
    # large constant rather than computing EIG on [None] (which would
    # break the math).
    if candidates == [None]:
        eig = 1e6  # ranked above any real EIG
    else:
        eig = expected_information_gain(belief, candidates, weight=hypothetical_weight)
    
    if isinstance(belief, Belief):
        mu, _ = belief.predict()
        best_guess = mu if belief.n_updates > 0 else None
        belief_type = "gaussian"
    elif isinstance(belief, CategoricalBelief):
        best_cat, _ = belief.predict()
        best_guess = best_cat
        belief_type = "categorical"
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")
    
    return Question(
        belief_name=belief.name,
        belief_type=belief_type,
        candidate_values=candidates,
        expected_information_gain=eig,
        current_confidence=belief.confidence(),
        current_best_guess=best_guess,
    )


def rank_questions(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    k: int = 5,
    confidence_threshold: float = 0.7,
    hypothetical_weight: float = DEFAULT_HYPOTHETICAL_WEIGHT,
    n_candidates: int = DEFAULT_N_CANDIDATES,
) -> list[Question]:
    """
    Return the top-k questions the brain should ask, ranked by EIG.
    
    Pipeline:
      1. Find beliefs below confidence threshold (these have room to learn)
      2. For each, generate candidate values
      3. Compute expected information gain for each
      4. Sort by EIG descending, return top-k
    
    Args:
      k: how many questions to return
      confidence_threshold: only consider beliefs below this confidence
      hypothetical_weight: precision of the imagined answer (higher = more confident
                          we'd believe the answer)
      n_candidates: how many candidate values per belief
    
    Returns: list of Question objects sorted by EIG (highest first).
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    # Step 1: find candidate beliefs (uncertain ones)
    # We pull more than k because some may have low EIG even if uncertain.
    candidates = most_uncertain_beliefs(
        network, k=k * 4, threshold=confidence_threshold
    )
    
    # Step 2 + 3: build a Question for each, computing EIG
    questions = []
    for belief_name, _confidence in candidates:
        belief = net.beliefs[belief_name]
        candidate_values = generate_candidates(belief, n=n_candidates)
        if not candidate_values:
            # Skip beliefs we can't generate candidates for (empty categoricals)
            continue
        q = evaluate_question(
            belief,
            candidates=candidate_values,
            hypothetical_weight=hypothetical_weight,
        )
        questions.append(q)
    
    # Step 4: sort by EIG, return top-k
    questions.sort(key=lambda q: q.expected_information_gain, reverse=True)
    return questions[:k]
