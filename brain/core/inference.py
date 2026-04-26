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


# ─────────────────────────────────────────────────────────────────
# Stage B: Joint observations and predictions (Day 7-B)
# ─────────────────────────────────────────────────────────────────

from dataclasses import dataclass


@dataclass
class Observation:
    """
    A single piece of evidence in a joint observation event.
    
    For Gaussian beliefs: value is float, weight is precision.
    For categorical beliefs: value is str (category), weight is evidence weight.
    """
    belief_name: str
    value: object  # float or str depending on belief type
    weight: float = 1.0


def joint_observation(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    observations: list[Observation],
    propagate: bool = True,
) -> dict[str, float]:
    """
    Apply multiple simultaneous evidence updates as one atomic event.
    
    All direct updates run first (no propagation). Then propagation runs
    once for each observation, after all direct updates are applied. This
    avoids the case where intermediate propagation distorts later updates.
    
    Returns dict {belief_name: surprise} for everything that got updated.
    
    Raises:
      KeyError: if any observation references an unknown belief
      TypeError: for unsupported network types
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    # Validate all references first — fail loudly before doing anything
    for obs in observations:
        if obs.belief_name not in net.beliefs:
            raise KeyError(
                f"Observation references unknown belief: {obs.belief_name!r}"
            )
        if obs.weight < 0:
            raise ValueError(
                f"Observation weight must be >= 0, got {obs.weight} "
                f"for {obs.belief_name!r}"
            )
    
    # Phase 1: apply all direct updates without propagation
    surprises = {}
    for obs in observations:
        s = net.update(
            obs.belief_name,
            evidence_value=obs.value,
            evidence_precision_or_weight=obs.weight,
            propagate=False,
        )
        surprises.update(s)
    
    # Phase 2: now run propagation, once per observation
    if propagate:
        for obs in observations:
            # Re-issue the update WITH propagation, but with weight=0
            # to avoid double-counting the direct update.
            # Wait — that won't work because update() always applies the
            # evidence. We need a different approach: manually walk the
            # neighbors of each updated belief.
            belief = net.beliefs[obs.belief_name]
            for neighbor_name, edge_weight in net.edges.get(
                obs.belief_name, {}
            ).items():
                from brain.core.network import EDGE_FLOOR, PROPAGATION_FACTOR
                if edge_weight < EDGE_FLOOR:
                    continue
                neighbor = net.beliefs[neighbor_name]
                propagated_strength = (
                    obs.weight * edge_weight * PROPAGATION_FACTOR
                )
                # Type-aware propagation, same rule as BeliefNetwork.update()
                try:
                    if (isinstance(neighbor, Belief)
                            and isinstance(obs.value, (int, float))):
                        s = neighbor.update(
                            evidence_value=float(obs.value),
                            evidence_precision=propagated_strength,
                        )
                        surprises[neighbor_name] = s
                    elif (isinstance(neighbor, CategoricalBelief)
                            and isinstance(obs.value, str)):
                        s = neighbor.update(
                            category=obs.value,
                            evidence_weight=propagated_strength,
                        )
                        surprises[neighbor_name] = s
                except Exception:
                    pass
        
        net.n_propagations += 1
    
    return surprises


def predict_observation(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    belief_name: str,
) -> dict:
    """
    Generate a prediction of what we'd expect to observe for a belief.
    
    This is the GENERATIVE direction of active inference.
    
    For Gaussian belief, returns:
        {"type": "gaussian", "mu": float, "sigma": float, "confidence": float}
    
    For categorical belief, returns:
        {"type": "categorical", "distribution": {cat: prob, ...},
         "best": (cat, prob), "confidence": float}
    
    For an uninformative belief, the prediction is maximally uncertain:
        - Gaussian: sigma = inf
        - Categorical: empty distribution
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    if belief_name not in net.beliefs:
        raise KeyError(f"Unknown belief: {belief_name!r}")
    
    belief = net.beliefs[belief_name]
    
    if isinstance(belief, Belief):
        mu, sigma = belief.predict()
        return {
            "type": "gaussian",
            "mu": mu,
            "sigma": sigma,
            "confidence": belief.confidence(),
        }
    
    elif isinstance(belief, CategoricalBelief):
        distribution = belief.probabilities()
        best_cat, best_prob = belief.predict()
        return {
            "type": "categorical",
            "distribution": distribution,
            "best": (best_cat, best_prob),
            "confidence": belief.confidence(),
        }
    
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def predict_all(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    only_uncertain: bool = False,
    threshold: float = 0.5,
) -> dict[str, dict]:
    """
    Generate predictions for every belief in the network.
    
    If only_uncertain=True, returns only beliefs below confidence threshold —
    i.e., the things the brain is least sure about. Useful for the
    curiosity engine.
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    predictions = {}
    for name, belief in net.beliefs.items():
        if only_uncertain and belief.confidence() >= threshold:
            continue
        predictions[name] = predict_observation(network, name)
    return predictions
