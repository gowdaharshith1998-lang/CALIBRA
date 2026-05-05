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
import random
from typing import Optional, Union

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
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
# Proper variational free energy (Week 3-4 fix — Stage 4 of free-energy fix)
# 
# F = KL(posterior || prior) - mean_log_likelihood
# 
# Lower F = better. F goes negative when accuracy outweighs complexity
# (evidence well-supports the belief, no over-commitment). F goes positive
# when belief moved far from prior without being supported by evidence.
#
# Requires Stages 1-3: priors snapshotted on Belief/CategoricalBelief,
# log_likelihood_sum accumulated during update(), persistence v2.
# ─────────────────────────────────────────────────────────────────


def _digamma(x: float) -> float:
    """
    Numerical approximation of the digamma function ψ(x) = d/dx log Γ(x).
    
    Used in Dirichlet KL divergence. Stdlib doesn't include digamma.
    Uses the recurrence ψ(x+1) = ψ(x) + 1/x to push x into the asymptotic
    range, then applies the asymptotic series.
    
    Accurate to ~10 decimal places for x > 0.
    """
    if x <= 0:
        # Digamma has poles at non-positive integers; we never call it there
        # in practice (Dirichlet alphas are floored at ALPHA_FLOOR > 0).
        raise ValueError(f"_digamma requires x > 0, got {x}")
    
    result = 0.0
    # Push x up to at least 6 using the recurrence
    while x < 6.0:
        result -= 1.0 / x
        x += 1.0
    
    # Asymptotic expansion for large x
    inv = 1.0 / x
    inv2 = inv * inv
    result += math.log(x) - 0.5 * inv
    result -= inv2 * (1.0/12.0 - inv2 * (1.0/120.0 - inv2 * 1.0/252.0))
    return result


def _kl_gaussian(mu_q: float, tau_q: float, mu_p: float, tau_p: float) -> float:
    """
    KL divergence between two Gaussians: KL(N(mu_q, tau_q) || N(mu_p, tau_p)).
    
    tau is precision (1/variance). Closed form:
      KL = 0.5 * [tau_p*(mu_q - mu_p)^2 + tau_p/tau_q - 1 - log(tau_p/tau_q)]
    
    Returns 0.0 when both distributions are uninformative (tau <= EPSILON).
    """
    if tau_q <= EPSILON or tau_p <= EPSILON:
        # Uninformative — KL is undefined / zero by convention
        return 0.0
    
    ratio = tau_p / tau_q
    return 0.5 * (
        tau_p * (mu_q - mu_p) ** 2
        + ratio
        - 1.0
        - math.log(ratio)
    )


def _kl_dirichlet(alphas_q: dict, alphas_p: dict) -> float:
    """
    KL divergence between two Dirichlets: KL(Dir(alphas_q) || Dir(alphas_p)).
    
    Closed form (sums over the union of categories):
      KL = log Γ(Σα_q) - Σ log Γ(α_q,i)
         - log Γ(Σα_p) + Σ log Γ(α_p,i)
         + Σ (α_q,i - α_p,i) * (ψ(α_q,i) - ψ(Σα_q))
    
    For categories present in only one distribution, we treat the missing
    side as having alpha = ALPHA_FLOOR (matches CategoricalBelief behavior).
    """
    from brain.core.categorical_belief import ALPHA_FLOOR
    
    if not alphas_q or not alphas_p:
        return 0.0
    
    # Union of categories — both distributions need entries for each
    all_cats = set(alphas_q) | set(alphas_p)
    
    a_q = {c: alphas_q.get(c, ALPHA_FLOOR) for c in all_cats}
    a_p = {c: alphas_p.get(c, ALPHA_FLOOR) for c in all_cats}
    
    sum_q = sum(a_q.values())
    sum_p = sum(a_p.values())
    
    # log Γ(Σα_q) - Σ log Γ(α_q,i)
    term1 = math.lgamma(sum_q) - sum(math.lgamma(a) for a in a_q.values())
    # -log Γ(Σα_p) + Σ log Γ(α_p,i)
    term2 = -math.lgamma(sum_p) + sum(math.lgamma(a) for a in a_p.values())
    # Σ (α_q,i - α_p,i) * (ψ(α_q,i) - ψ(Σα_q))
    psi_sum_q = _digamma(sum_q)
    term3 = sum(
        (a_q[c] - a_p[c]) * (_digamma(a_q[c]) - psi_sum_q)
        for c in all_cats
    )
    
    return term1 + term2 + term3


def belief_free_energy_proper(belief) -> float:
    """
    Compute textbook variational free energy of a single belief.
    
    F = KL(posterior || prior) - mean_log_likelihood
    
    Lower F = better. F = 0 when belief hasn't moved from prior and has no
    evidence (uninformative state). F < 0 when evidence well-supports the
    current state. F > 0 when belief moved far from prior without sufficient
    evidence.
    
    Requires Stages 1-2 fields: prior_mu/prior_tau (Belief),
    prior_alphas (CategoricalBelief), log_likelihood_sum (both).
    """
    if isinstance(belief, Belief):
        # Uninformative (never updated) — F = 0
        if belief.tau <= EPSILON or belief.n_updates == 0:
            return 0.0
        
        complexity = _kl_gaussian(
            belief.mu, belief.tau,
            belief.prior_mu, belief.prior_tau
        )
        # Mean log-likelihood of evidence under current state
        accuracy = belief.log_likelihood_sum / belief.n_updates
        return COMPLEXITY_WEIGHT * complexity - accuracy
    
    elif isinstance(belief, CategoricalBelief):
        if not belief.alphas or belief.n_updates == 0:
            return 0.0
        
        complexity = _kl_dirichlet(belief.alphas, belief.prior_alphas)
        accuracy = belief.log_likelihood_sum / belief.n_updates
        return COMPLEXITY_WEIGHT * complexity - accuracy

    elif isinstance(belief, OpenCategoricalBelief):
        if not getattr(belief, "canonicals", None) or belief.n_updates == 0:
            return 0.0

        alphas_q = {
            str(c["canonical_text"]): float(c["count"])
            for c in belief.canonicals
        }
        # Symmetric Dirichlet prior over the currently-active canonical set.
        alpha0 = 1.0
        alphas_p = {k: alpha0 for k in alphas_q.keys()}
        complexity = _kl_dirichlet(alphas_q, alphas_p)
        accuracy = belief.log_likelihood_sum / belief.n_updates
        return COMPLEXITY_WEIGHT * complexity - accuracy
    
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def total_free_energy_proper(
    network: Union[BeliefNetwork, HierarchicalNetwork]
) -> float:
    """
    Total textbook variational free energy across the network.
    
    Lower = better. This is the quantity active inference minimizes.
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    return sum(belief_free_energy_proper(b) for b in net.beliefs.values())


def free_energy_breakdown_proper(
    network: Union[BeliefNetwork, HierarchicalNetwork]
) -> dict[str, float]:
    """Per-belief textbook free energy contributions."""
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")
    
    return {name: belief_free_energy_proper(b) for name, b in net.beliefs.items()}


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


# ============================================================
# Phase 4b.0 — Joint log-likelihood for network-level scoring (BMR)
# ============================================================
#
# Per-belief F (belief_free_energy_proper above) is the right quantity
# for individual belief queries, but does NOT compose across the network
# in a way that supports merge decisions. The network-level quantity
# below -- joint log-likelihood of all observed evidence under the
# network's predictive distributions -- DOES compose, and is the signal
# BMR uses to distinguish redundant merges from incoherent merges.
#
# See LAB_NOTEBOOK.md (May 1, 2026 entry) for the diagnosis.

# Probability floor for unknown observations under joint scoring.
_EPSILON_PROB = 1e-6


def _log_likelihood_nig_belief(belief, obs: float) -> float:
    """log p(obs | NIG-Gaussian posterior).

    Uses the posterior predictive Student-t distribution, which is the
    exact conjugate predictive under the Normal-Inverse-Gamma prior
    (Murphy 2007 Sec 3, Eq. 99-100):

        x ~ StudentT(loc=mu, scale=sqrt(sigma_sq*(kappa+1)/kappa), df=nu)

    For nu >> 1 this approaches Gaussian; for small nu it has fatter
    tails (correctly captures uncertainty about the variance itself).
    Important for BMR because most merge candidates are low-confidence
    beliefs with small nu.
    """
    if belief.n_updates == 0:
        return 0.0

    mu = belief.mu
    nu = belief.nu
    kappa = belief.kappa
    sigma_sq = belief.sigma_sq

    scale_sq = sigma_sq * (kappa + 1.0) / kappa
    if scale_sq <= 0:
        return math.log(_EPSILON_PROB)

    scale = math.sqrt(scale_sq)
    z = (obs - mu) / scale

    log_gamma_term = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0)
    log_norm_term = -0.5 * math.log(nu * math.pi) - math.log(scale)
    log_kernel = -((nu + 1.0) / 2.0) * math.log(1.0 + (z * z) / nu)

    return log_gamma_term + log_norm_term + log_kernel


def _log_likelihood_plain_gaussian(belief, obs: float) -> float:
    """log p(obs | plain (non-NIG) Gaussian posterior)."""
    if belief.n_updates == 0:
        return 0.0
    sigma_sq = 1.0 / max(belief.tau, 1e-12)
    if sigma_sq <= 0:
        return math.log(_EPSILON_PROB)
    z_sq = (obs - belief.mu) ** 2 / sigma_sq
    return -0.5 * math.log(2 * math.pi * sigma_sq) - 0.5 * z_sq


def _log_likelihood_categorical_belief(belief, obs: str) -> float:
    """log p(obs | Dirichlet posterior). Standard Dirichlet predictive."""
    if belief.n_updates == 0 or not belief.alphas:
        return 0.0
    total = sum(belief.alphas.values())
    if total <= 0:
        return math.log(_EPSILON_PROB)
    alpha_c = belief.alphas.get(obs, 0.0)
    if alpha_c <= 0:
        return math.log(_EPSILON_PROB)
    return math.log(alpha_c / total)


def _log_likelihood_open_categorical_belief(belief, obs: str) -> float:
    """log p(obs | OpenCategoricalBelief posterior).

    Find nearest canonical by embedding similarity. Above threshold:
    p = canonical.count / total. Below threshold: p = epsilon.

    Differs from belief.surprise() which returns +inf for below-threshold;
    joint-F sums must remain finite.
    """
    if belief.n_updates == 0 or not belief.canonicals:
        return 0.0

    total = sum(c["count"] for c in belief.canonicals)
    if total <= 0:
        return math.log(_EPSILON_PROB)

    idx, similarity = belief._find_matching_canonical(obs)
    if idx is None or similarity < belief.value_match_threshold:
        return math.log(_EPSILON_PROB)

    prob = belief.canonicals[idx]["count"] / total
    if prob <= 0:
        return math.log(_EPSILON_PROB)
    return math.log(prob)


def _log_likelihood_dispatch(belief, obs) -> float:
    """Dispatch to the right log-likelihood function by belief type."""
    from brain.core.belief import Belief
    from brain.core.categorical_belief import CategoricalBelief
    from brain.core.open_categorical import OpenCategoricalBelief

    if isinstance(belief, Belief) and belief._is_niw():
        return _log_likelihood_nig_belief(belief, float(obs))
    elif isinstance(belief, Belief):
        return _log_likelihood_plain_gaussian(belief, float(obs))
    elif isinstance(belief, OpenCategoricalBelief):
        return _log_likelihood_open_categorical_belief(belief, str(obs))
    elif isinstance(belief, CategoricalBelief):
        return _log_likelihood_categorical_belief(belief, str(obs))
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def joint_log_likelihood(
    network,
    *,
    sample_size=None,
    seed=None,
):
    """Sum of log p(obs | belief.posterior) over every (belief, obs) pair
    in the network's evidence_logs.

    True network-level scalar that BMR uses to score merges. When two
    beliefs are merged, the merged belief's evidence log is the union
    of the originals'. Re-scoring under the merged posterior tells you
    whether the merge fits the joint evidence (high lls -> accept) or
    not (low lls -> reject).
    """
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")

    rng = random.Random(seed) if seed is not None else random.Random()

    total = 0.0
    for belief in net.beliefs.values():
        evidence = getattr(belief, "evidence_log", [])
        if not evidence:
            continue

        if sample_size is not None and len(evidence) > sample_size:
            sampled = rng.sample(evidence, sample_size)
        else:
            sampled = evidence

        for obs in sampled:
            total += _log_likelihood_dispatch(belief, obs)

    return total


def joint_free_energy(
    network,
    *,
    sample_size=None,
    seed=None,
    complexity_weight=1.0,
):
    """Network-level variational free energy: F = complexity - accuracy.

    accuracy   = joint_log_likelihood (sum of log p(obs | posterior))
    complexity = sum of per-belief KL(posterior || prior)

    KL composes correctly across the network (independent factors).
    Accuracy didn't compose under per-belief F; joint_log_likelihood
    fixes that.
    """
    from brain.core.belief import Belief
    from brain.core.categorical_belief import CategoricalBelief

    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")

    accuracy = joint_log_likelihood(network, sample_size=sample_size, seed=seed)

    complexity = 0.0
    for belief in net.beliefs.values():
        if isinstance(belief, Belief):
            if belief.prior_tau > 0:
                if belief._is_niw() and belief.sigma_sq > 0:
                    posterior_tau = 1.0 / belief.sigma_sq
                else:
                    posterior_tau = max(belief.tau, 1e-12)
                complexity += _kl_gaussian(
                    belief.mu, posterior_tau,
                    belief.prior_mu, belief.prior_tau,
                )
        elif isinstance(belief, CategoricalBelief):
            if belief.alphas and belief.prior_alphas:
                complexity += _kl_dirichlet(belief.alphas, belief.prior_alphas)

    # Phase 4b.2 fix B: per-belief complexity tax.
    # Each belief in the network adds a fixed cost. Merging two beliefs
    # into one always saves exactly this amount. This is BIC-style
    # parameter counting — required for Categorical and especially
    # OpenCategorical merges to show ΔF < 0 on redundant pairs (without
    # this, the per-belief KL terms can wash out and ΔF stays at 0).
    _BELIEF_COMPLEXITY_TAX = 1.0
    belief_count_penalty = _BELIEF_COMPLEXITY_TAX * len(net.beliefs)

    return complexity_weight * complexity + belief_count_penalty - accuracy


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
