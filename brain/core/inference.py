"""
Active inference engine — Stage A: belief commitment scoring.

================================================================
KNOWN LIMITATION (Day 7 — to revisit in Week 3-4):
The current implementation does NOT compute textbook variational
free energy correctly. The signs come out reversed from what the
free energy principle requires (lower-better). Empirically:
  - Confirmed beliefs:     F ≈ +0.05  (should be more negative)
  - Uncertain beliefs:     F ≈ -2.16  (should be less negative)
  - Concentrated dists:    F ≈ +0.04  (should be more negative)
  - Uniform dists:         F ≈ 0.00   (should be less negative)

The quantity we compute is COHERENT (positive correlations with
commitment) but NOT correctly signed for free-energy-minimization
decision making. We're treating it as a "belief commitment score"
for now, not as a quantity to be minimized.

To fix properly (Week 3-4, when curiosity engine needs it):
  - Track per-belief evidence trajectory (current Belief class doesn't)
  - Compute KL(posterior || prior) using the actual prior at each update
  - Compute accuracy as E[log p(observation | state)] over evidence

For now: we use these scores for ranking commitment, NOT for
gradient/minimization. The most_uncertain_beliefs() function below
uses confidence directly (correct), not F.
================================================================
"""

from __future__ import annotations
import math
from typing import Optional, Union

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork


# Scaling factor for complexity vs accuracy in the F = C - A decomposition.
# 1.0 = textbook. Lower = penalize over-commitment less. Higher = more.
COMPLEXITY_WEIGHT = 1.0


def belief_commitment_score(belief) -> float:
    """
    Compute free energy contribution of a single belief.
    
    For a Gaussian belief:
      complexity ≈ 0.5 * log(tau / 2π)   [precision-driven]
      accuracy ≈ tau / (tau + 1)          [confidence as fit proxy]
      F = COMPLEXITY_WEIGHT * complexity - accuracy
    
    For a CategoricalBelief:
      complexity ≈ entropy reduction from uniform
      accuracy ≈ confidence
      F = COMPLEXITY_WEIGHT * complexity - accuracy
    
    Returns 0.0 for an uninformative (never-updated) belief — no commitment,
    no fit, free energy contribution is zero.
    """
    if isinstance(belief, Belief):
        if belief.tau <= EPSILON or belief.n_updates == 0:
            return 0.0
        complexity = 0.5 * math.log(belief.tau / (2 * math.pi))
        accuracy = belief.tau / (belief.tau + 1.0)
        return COMPLEXITY_WEIGHT * complexity - accuracy
    
    elif isinstance(belief, CategoricalBelief):
        if not belief.alphas or belief.n_updates == 0:
            return 0.0
        # Complexity = log(num_categories) - entropy
        # (How far from uniform are we — i.e., how committed)
        n_cats = len(belief.alphas)
        if n_cats <= 1:
            # Single category — no choice, no complexity
            complexity = 0.0
        else:
            max_entropy = math.log(n_cats)
            complexity = max_entropy - belief.entropy()
        accuracy = belief.confidence()
        return COMPLEXITY_WEIGHT * complexity - accuracy
    
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def total_commitment_score(network: Union[BeliefNetwork, HierarchicalNetwork]) -> float:
    """
    Compute total free energy summed across all beliefs in the network.
    
    Lower = brain is in better state (well-fit, appropriately committed).
    Higher = brain has surprises or over-commitments that need resolving.
    
    Works on both BeliefNetwork and HierarchicalNetwork.
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    return sum(belief_commitment_score(b) for b in net.beliefs.values())


def commitment_score_breakdown(
    network: Union[BeliefNetwork, HierarchicalNetwork]
) -> dict[str, float]:
    """
    Return per-belief free energy contributions.
    Useful for debugging — see which beliefs are contributing what.
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    return {name: belief_commitment_score(b) for name, b in net.beliefs.items()}


def most_uncertain_beliefs(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    k: int = 5,
    threshold: float = 0.5,
) -> list[tuple[str, float]]:
    """
    Return the top-k most uncertain beliefs (lowest confidence).
    Filters to beliefs below confidence threshold.
    
    This is a foundational query for the curiosity engine in Week 3-4 —
    "what should the brain ask about?"
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    candidates = [
        (name, b.confidence())
        for name, b in net.beliefs.items()
        if b.confidence() < threshold
    ]
    candidates.sort(key=lambda x: x[1])  # ascending confidence (least confident first)
    return candidates[:k]



# ─────────────────────────────────────────────────────────────────
# Backward-compatibility aliases (DEPRECATED — will be removed)
# These names imply textbook free energy, which this Stage A
# implementation does NOT correctly compute. Use the *_commitment_score
# names. Aliases kept temporarily for test compatibility.
# ─────────────────────────────────────────────────────────────────

belief_free_energy = belief_commitment_score
total_free_energy = total_commitment_score
free_energy_breakdown = commitment_score_breakdown
