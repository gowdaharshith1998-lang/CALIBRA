"""
bmr.py — Phase 4b: Bayesian Model Reduction.

The inverse of observe(). Where observe() grows the network from data,
bmr() prunes it: periodically samples pairs of beliefs and merges them
if the merge decreases total free energy.

The math is the gatekeeper:
  - Two redundant beliefs cost complexity but don't add explanatory
    power → merging lowers F → accept.
  - Two genuinely-different beliefs each explain different evidence →
    merging would explain both worse → F rises → reject.

This module ships in three stages within Phase 4b:

  4b.1 (this file): NIG-Gaussian merges only. propose_merge() and
       apply_merge() handle Belief+Belief pairs where both have NIG
       params set. Cross-type or non-NIG pairs raise NotImplementedError.

  4b.2 (next): Extend to OpenCategoricalBelief and CategoricalBelief.
       Type-mismatch refusal. Open-cat re-clustering inside the merged
       belief.

  4b.3 (final): bmr_sweep() with embedding-targeted candidate selection
       + random fallback. Edge rewriting. Audit trail. Idempotency.

Reference: AXIOM Algorithm 2 (Heins et al., May 2025, arXiv:2505.24784)
and Murphy (2007) "Conjugate Bayesian analysis of the Gaussian
distribution" §3 for the closed-form NIG merge.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Union, List
import math

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork


# Default minimum F-decrease required to accept a merge. Smaller values
# than this are treated as numerical noise and the merge is rejected to
# prevent merge-thrashing (oscillation between merged and split states).
DEFAULT_F_EPSILON = 0.1


# ============================================================
# Result dataclasses
# ============================================================


@dataclass
class MergeProposal:
    """The output of propose_merge(). Tells caller what would happen
    without actually doing it.

    Attributes:
        belief_a, belief_b: names of the two candidates (input order).
        accepted: whether F-decrease + epsilon test passed.
        f_before: total network F before the hypothetical merge.
        f_after: total network F after the hypothetical merge.
        delta_f: f_after - f_before. Negative means merge improves things.
        epsilon: the threshold that was applied.
        winner_name: name the merged belief would take (higher-confidence
                     of the two; ties broken by alphabetical order).
        loser_name: the other name; would be discarded but recorded in
                    the merged belief's merged_from field for audit.
        reason: human-readable explanation.
    """
    belief_a: str
    belief_b: str
    accepted: bool
    f_before: float
    f_after: float
    delta_f: float
    epsilon: float
    winner_name: Optional[str]
    loser_name: Optional[str]
    reason: str


# ============================================================
# Helpers
# ============================================================


def _resolve_network(network: Union[BeliefNetwork, HierarchicalNetwork]) -> BeliefNetwork:
    """Return the underlying BeliefNetwork. Mirrors calibration.py's pattern."""
    if isinstance(network, HierarchicalNetwork):
        return network.network
    if isinstance(network, BeliefNetwork):
        return network
    raise TypeError(f"Unknown network type: {type(network).__name__}")


def _both_nig_gaussian(a, b) -> bool:
    """True if both are Belief with NIG params set."""
    return (
        isinstance(a, Belief)
        and isinstance(b, Belief)
        and a._is_niw()
        and b._is_niw()
    )


def _pick_winner_name(net: BeliefNetwork, name_a: str, name_b: str) -> tuple[str, str]:
    """Return (winner, loser) — winner is the higher-confidence belief.

    Ties broken alphabetically (deterministic for tests).
    """
    conf_a = net.beliefs[name_a].confidence()
    conf_b = net.beliefs[name_b].confidence()
    if conf_a > conf_b:
        return (name_a, name_b)
    if conf_b > conf_a:
        return (name_b, name_a)
    # Tie — alphabetical
    if name_a < name_b:
        return (name_a, name_b)
    return (name_b, name_a)


def _merge_nig(a: Belief, b: Belief, merged_name: str) -> Belief:
    """Closed-form merge of two NIG-Gaussian beliefs into one.

    Math (Murphy 2007 §3, NIG conjugate combination):
      kappa_m = kappa_a + kappa_b
      nu_m    = nu_a + nu_b
      mu_m    = (kappa_a * mu_a + kappa_b * mu_b) / kappa_m
      sigma_sq_m derives from the sufficient stats so the merged posterior
        matches what you'd get from observing all of a's pseudo-observations
        plus all of b's pseudo-observations:

        ss_a = nu_a * sigma_sq_a + kappa_a * (mu_a - mu_m)^2
        ss_b = nu_b * sigma_sq_b + kappa_b * (mu_b - mu_m)^2
        sigma_sq_m = (ss_a + ss_b) / nu_m

      The (mu_a - mu_m)^2 terms account for between-component variance:
      when two beliefs disagree on the mean, merging them produces a
      higher variance than either had individually. Correct behavior.

    Other fields:
      n_updates           = sum
      log_likelihood_sum  = sum
      tau                 = 1 / sigma_sq_m  (synced for predict/surprise)
      prior_*             = snapshot of merged params (new prior == new posterior
                            at the merge moment, since the merge is itself a
                            Bayesian update on the joint evidence)
    """
    kappa_m = a.kappa + b.kappa
    nu_m = a.nu + b.nu
    mu_m = (a.kappa * a.mu + b.kappa * b.mu) / kappa_m

    ss_a = a.nu * a.sigma_sq + a.kappa * (a.mu - mu_m) ** 2
    ss_b = b.nu * b.sigma_sq + b.kappa * (b.mu - mu_m) ** 2
    sigma_sq_m = (ss_a + ss_b) / nu_m

    merged = Belief(
        name=merged_name,
        mu=mu_m,
        kappa=kappa_m,
        nu=nu_m,
        sigma_sq=sigma_sq_m,
        n_updates=a.n_updates + b.n_updates,
        log_likelihood_sum=a.log_likelihood_sum + b.log_likelihood_sum,
        prior_mu=mu_m,
        prior_tau=1.0 / sigma_sq_m if sigma_sq_m > EPSILON else EPSILON,
        # Phase 4b.1: merged belief inherits the union of evidence logs
        # from both originals. This is what joint_free_energy scores
        # against — re-evaluating both originals' evidence under the
        # merged posterior is what distinguishes a redundant merge
        # (good fit, F decreases) from an incoherent merge (poor fit,
        # F increases).
        evidence_log=list(a.evidence_log) + list(b.evidence_log),
    )
    # __post_init__ syncs tau from sigma_sq for NIG beliefs, so tau is set.
    return merged


def _total_free_energy(network: BeliefNetwork) -> float:
    """Network-level variational free energy via joint_free_energy.

    Phase 4b.1: switched from sum-of-per-belief-F to the proper
    network-level F shipped in 4b.0. See LAB_NOTEBOOK.md May 1 entry
    for the diagnosis of why per-belief F doesn't compose for merge
    decisions.
    """
    from brain.core.inference import joint_free_energy
    return joint_free_energy(network)


# ============================================================
# Stage 4b.1 — propose_merge for NIG pairs
# ============================================================


def propose_merge(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    name_a: str,
    name_b: str,
    epsilon: float = DEFAULT_F_EPSILON,
) -> MergeProposal:
    """Compute whether merging beliefs a and b would lower total F.

    Stage 4b.1: only NIG-Gaussian pairs supported. Other type combos
    raise NotImplementedError until 4b.2.

    Does NOT mutate the network. Caller decides whether to apply.

    Args:
        network: BeliefNetwork or HierarchicalNetwork.
        name_a, name_b: belief names. Must both exist. Order is irrelevant.
        epsilon: minimum F-decrease required to accept (default 0.1).

    Returns:
        MergeProposal capturing F before/after, delta, accepted flag,
        winner/loser names, and a human-readable reason.

    Raises:
        ValueError: if either name not in network, or both names are
                    the same belief.
        NotImplementedError: if either belief is not a NIG-Gaussian
                             (extension to other types in 4b.2).
    """
    if epsilon < 0:
        raise ValueError(f"epsilon must be >= 0, got {epsilon}")
    if name_a == name_b:
        raise ValueError(
            f"Cannot merge a belief with itself: {name_a!r}"
        )

    net = _resolve_network(network)

    if name_a not in net.beliefs:
        raise ValueError(f"Belief {name_a!r} not found in network")
    if name_b not in net.beliefs:
        raise ValueError(f"Belief {name_b!r} not found in network")

    a = net.beliefs[name_a]
    b = net.beliefs[name_b]

    if not _both_nig_gaussian(a, b):
        # Stage 4b.1: only NIG-Gaussian pairs supported. Other types
        # arrive in 4b.2.
        raise NotImplementedError(
            f"Stage 4b.1 only supports NIG-Gaussian belief pairs. "
            f"Got {type(a).__name__} (NIG={isinstance(a, Belief) and a._is_niw()}) "
            f"and {type(b).__name__} (NIG={isinstance(b, Belief) and b._is_niw()}). "
            f"4b.2 will add Categorical / OpenCategorical support."
        )

    # Compute F before — joint F over the live network.
    f_before = _total_free_energy(net)

    # Construct the hypothetical merged belief without mutating the network.
    winner_name, loser_name = _pick_winner_name(net, name_a, name_b)
    merged = _merge_nig(a, b, merged_name=winner_name)

    # Phase 4b.1: build a real clone of the network with the merge
    # actually applied, then compute joint F on the clone. Per-belief
    # F deltas don't compose under joint-F; we have to evaluate the
    # full post-merge state.
    hypothetical_net = BeliefNetwork()
    for name, belief in net.beliefs.items():
        if name == name_a or name == name_b:
            continue
        hypothetical_net.beliefs[name] = belief
    hypothetical_net.beliefs[winner_name] = merged

    f_after = _total_free_energy(hypothetical_net)
    delta_f = f_after - f_before

    accepted = delta_f < -epsilon

    if accepted:
        reason = (
            f"Merge would lower total F by {-delta_f:.4f} "
            f"(epsilon={epsilon}). Accepted."
        )
    else:
        reason = (
            f"Merge would change total F by {delta_f:+.4f} "
            f"(epsilon={epsilon}). Rejected — must lower F by more than "
            f"{epsilon} to accept."
        )

    return MergeProposal(
        belief_a=name_a,
        belief_b=name_b,
        accepted=accepted,
        f_before=f_before,
        f_after=f_after,
        delta_f=delta_f,
        epsilon=epsilon,
        winner_name=winner_name,
        loser_name=loser_name,
        reason=reason,
    )


# ============================================================
# Stage 4b.1 — apply_merge for NIG pairs
# ============================================================


def apply_merge(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    proposal: MergeProposal,
) -> Belief:
    """Apply an accepted MergeProposal. Mutates the network.

    Stage 4b.1: only NIG-Gaussian merges supported.

    The merged belief takes the winner's name. The loser's name is
    recorded in the merged belief's `merged_from` list for audit.
    Edge rewriting is deferred to 4b.3 (the sweep).

    Args:
        network: same network the proposal was computed against.
        proposal: a MergeProposal with accepted=True. Rejected proposals
                  raise ValueError.

    Returns:
        The merged Belief object now in the network.

    Raises:
        ValueError: if proposal.accepted is False, or if either belief
                    is no longer in the network (race), or if the types
                    no longer match (race).
        NotImplementedError: as in propose_merge, for non-NIG pairs.
    """
    if not proposal.accepted:
        raise ValueError(
            f"Cannot apply rejected proposal. {proposal.reason}"
        )

    net = _resolve_network(network)

    name_a = proposal.belief_a
    name_b = proposal.belief_b

    if name_a not in net.beliefs:
        raise ValueError(
            f"Belief {name_a!r} no longer in network — race with another mutation."
        )
    if name_b not in net.beliefs:
        raise ValueError(
            f"Belief {name_b!r} no longer in network — race with another mutation."
        )

    a = net.beliefs[name_a]
    b = net.beliefs[name_b]

    if not _both_nig_gaussian(a, b):
        raise NotImplementedError(
            f"Stage 4b.1 only supports NIG-Gaussian merges; types changed "
            f"between propose and apply. Got {type(a).__name__}, {type(b).__name__}."
        )

    winner_name = proposal.winner_name
    loser_name = proposal.loser_name

    merged = _merge_nig(a, b, merged_name=winner_name)
    # Audit trail: which originals contributed to this merged belief.
    # We attach it as a private attribute since Belief's dataclass fields
    # are fixed; a follow-up commit can promote this to a real field if
    # we want it persisted. For 4b.1 we only need it in-memory.
    merged._merged_from = [name_a, name_b]

    # Remove originals, add merged. Order matters: remove both before adding
    # so we don't trip on a name collision when winner_name == name_a.
    del net.beliefs[name_a]
    del net.beliefs[name_b]
    net.beliefs[winner_name] = merged

    return merged
