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
from typing import Optional, Union, List, Tuple
import math
import random

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import (
    OpenCategoricalBelief,
    _encode_one,
    _cosine,
)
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
    """True if both are Belief with NIG params set.

    Kept for backward compatibility — _classify_pair below is the
    richer helper used by 4b.2 dispatch.
    """
    return (
        isinstance(a, Belief)
        and isinstance(b, Belief)
        and a._is_niw()
        and b._is_niw()
    )


def _classify_pair(a, b) -> str:
    """Classify a belief pair for merge dispatch.

    Returns one of:
      'nig'              — both NIG-Gaussian Belief, ready to merge
      'categorical'      — both CategoricalBelief, ready to merge
      'open_categorical' — both OpenCategoricalBelief, ready to merge
      'plain_gaussian'   — at least one plain (non-NIG) Belief; refuse
      'cross_type'       — different belief types entirely; refuse

    Plain Gaussians are a Phase 0 holdover; mixing them with NIG would
    require lossy promotion that could corrupt the math. Refuse cleanly
    instead. Cross-type pairs are a structural disagreement — never
    silently coerced.
    """
    # NIG + NIG
    if (isinstance(a, Belief) and isinstance(b, Belief)
            and a._is_niw() and b._is_niw()):
        return "nig"

    # Both Belief but at least one is plain Gaussian (no NIG params)
    if isinstance(a, Belief) and isinstance(b, Belief):
        return "plain_gaussian"

    # Both OpenCategoricalBelief — checked BEFORE CategoricalBelief in
    # case OpenCategoricalBelief ever subclasses it (currently independent)
    if isinstance(a, OpenCategoricalBelief) and isinstance(b, OpenCategoricalBelief):
        return "open_categorical"

    # Both CategoricalBelief
    if isinstance(a, CategoricalBelief) and isinstance(b, CategoricalBelief):
        return "categorical"

    # Anything else is a cross-type pair
    return "cross_type"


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
        # Phase 4c.1: reliability counters sum across the merge
        n_confirmed=a.n_confirmed + b.n_confirmed,
        n_contradicted=a.n_contradicted + b.n_contradicted,
    )
    # __post_init__ syncs tau from sigma_sq for NIG beliefs, so tau is set.
    return merged


def _merge_categorical(a: CategoricalBelief, b: CategoricalBelief,
                       merged_name: str) -> CategoricalBelief:
    """Closed-form merge of two Dirichlet-Categorical beliefs.

    Math: under conjugate Dirichlet combination, the posterior alphas
    of two beliefs over the same alphabet just add pointwise. Categories
    present in only one input get their full count from that input.
    Same applies to the prior alphas — the merged prior is the pointwise
    sum of the two priors (this is what you'd get from observing both
    pseudo-evidence streams from a common prior of zero, which is
    consistent with how CategoricalBelief tracks its priors).

    Other fields:
      n_updates           = sum
      log_likelihood_sum  = sum
      evidence_log        = concat (4b.0)
    """
    # Pointwise sum of alphas (categories present in either)
    merged_alphas = dict(a.alphas)
    for cat, alpha in b.alphas.items():
        merged_alphas[cat] = merged_alphas.get(cat, 0.0) + alpha

    # Phase 4b.2 fix A: merged.prior is single belief's prior, not the
    # sum. The merged belief is ONE belief now, so its prior should be
    # what any single belief's prior would be. Summing both would make
    # KL(merged_alphas || merged_prior) artificially low (because both
    # numerator and denominator double), erasing the BMR signal that
    # consolidating to one belief is genuinely simpler. Keeping a's
    # prior is a clean choice — picking either input's is equally valid
    # since they're typically identical at network birth.
    merged_prior_alphas = dict(a.prior_alphas)
    # Categories present only in b's prior get folded in (otherwise
    # would be zero in the merged prior, which would cause infinity
    # in KL if merged_alphas has mass there)
    for cat, alpha in b.prior_alphas.items():
        if cat not in merged_prior_alphas:
            merged_prior_alphas[cat] = alpha

    merged = CategoricalBelief(
        name=merged_name,
        alphas=merged_alphas,
        prior_alphas=merged_prior_alphas,
        n_updates=a.n_updates + b.n_updates,
        log_likelihood_sum=a.log_likelihood_sum + b.log_likelihood_sum,
        evidence_log=list(a.evidence_log) + list(b.evidence_log),
        # Phase 4c.1: reliability counters sum across the merge
        n_confirmed=a.n_confirmed + b.n_confirmed,
        n_contradicted=a.n_contradicted + b.n_contradicted,
    )
    return merged


def _merge_open_categorical(a: OpenCategoricalBelief,
                            b: OpenCategoricalBelief,
                            merged_name: str) -> OpenCategoricalBelief:
    """Merge of two OpenCategoricalBelief instances.

    Algorithm:
      1. Concat the canonical lists from both inputs.
      2. Re-cluster: for each pair of canonicals in the merged set,
         if their embedding similarity >= max(a.threshold, b.threshold),
         fold the lower-count canonical into the higher-count one
         (count sum, alias accumulation).
      3. Threshold: max(a, b) — stricter wins so we don't accidentally
         fold canonicals one of the originals deliberately kept apart.
      4. Greedy single-pass clustering — O(N^2) but N is small at merge
         time (typically <20 canonicals per belief).
    """
    # Step 1: concat
    candidates = []
    for c in a.canonicals:
        candidates.append({
            "canonical_text": c["canonical_text"],
            "count": float(c["count"]),
            "embedding": c["embedding"],
            "aliases": list(c["aliases"]),
        })
    for c in b.canonicals:
        candidates.append({
            "canonical_text": c["canonical_text"],
            "count": float(c["count"]),
            "embedding": c["embedding"],
            "aliases": list(c["aliases"]),
        })

    # Step 2-3: greedy re-cluster
    threshold = max(a.value_match_threshold, b.value_match_threshold)
    merged_canonicals = _recluster_canonicals(candidates, threshold)

    merged = OpenCategoricalBelief(
        name=merged_name,
        canonicals=merged_canonicals,
        n_updates=a.n_updates + b.n_updates,
        log_likelihood_sum=a.log_likelihood_sum + b.log_likelihood_sum,
        value_match_threshold=threshold,
        evidence_log=list(a.evidence_log) + list(b.evidence_log),
        # Phase 4c.1: reliability counters sum across the merge
        n_confirmed=a.n_confirmed + b.n_confirmed,
        n_contradicted=a.n_contradicted + b.n_contradicted,
    )
    return merged


def _recluster_canonicals(candidates: list, threshold: float) -> list:
    """Greedy re-clustering pass over a list of canonical dicts.

    For each pair, if cosine similarity >= threshold, fold the
    lower-count one into the higher-count one. Lower-count's
    canonical_text becomes an alias of the higher; counts sum;
    alias lists concatenate (deduped).

    Returns a fresh list. Does not mutate inputs.
    """
    if not candidates:
        return []

    # Sort by count descending — higher-count canonicals "absorb" lower ones
    candidates = sorted(candidates, key=lambda c: -c["count"])

    keep = []
    absorbed = [False] * len(candidates)

    for i, c_i in enumerate(candidates):
        if absorbed[i]:
            continue
        # c_i is a "head" canonical; look for absorbable neighbors
        head = {
            "canonical_text": c_i["canonical_text"],
            "count": c_i["count"],
            "embedding": c_i["embedding"],
            "aliases": list(c_i["aliases"]),
        }
        for j in range(i + 1, len(candidates)):
            if absorbed[j]:
                continue
            c_j = candidates[j]
            # Same canonical_text — fold trivially (no embedding compare needed)
            if c_j["canonical_text"] == head["canonical_text"]:
                head["count"] += c_j["count"]
                # Concatenate aliases, dedupe
                for alias in c_j["aliases"]:
                    if alias not in head["aliases"]:
                        head["aliases"].append(alias)
                absorbed[j] = True
                continue
            # Different canonical_text — compare by embedding
            sim = _cosine(head["embedding"], c_j["embedding"])
            if sim >= threshold:
                head["count"] += c_j["count"]
                # The absorbed canonical_text becomes an alias of the head
                if c_j["canonical_text"] not in head["aliases"]:
                    head["aliases"].append(c_j["canonical_text"])
                # Plus any aliases the absorbed one had
                for alias in c_j["aliases"]:
                    if alias not in head["aliases"]:
                        head["aliases"].append(alias)
                absorbed[j] = True
        keep.append(head)

    return keep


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

    # Phase 4b.2 dispatch on belief-pair classification
    pair_kind = _classify_pair(a, b)

    if pair_kind == "cross_type":
        raise ValueError(
            f"Cannot merge {type(a).__name__} with {type(b).__name__}. "
            f"Cross-type merges are a structural disagreement, not a "
            f"missing feature."
        )

    if pair_kind == "plain_gaussian":
        raise ValueError(
            f"Cannot merge plain (non-NIG) Gaussian beliefs. Both must "
            f"have NIG params (kappa, nu, sigma_sq). Got a._is_niw()="
            f"{isinstance(a, Belief) and a._is_niw()}, b._is_niw()="
            f"{isinstance(b, Belief) and b._is_niw()}. Plain Gaussians "
            f"are a Phase 0 holdover; promote to NIG explicitly if "
            f"you need to merge them."
        )

    # Compute F before — joint F over the live network.
    f_before = _total_free_energy(net)

    # Construct the hypothetical merged belief without mutating the network.
    winner_name, loser_name = _pick_winner_name(net, name_a, name_b)

    if pair_kind == "nig":
        merged = _merge_nig(a, b, merged_name=winner_name)
    elif pair_kind == "categorical":
        merged = _merge_categorical(a, b, merged_name=winner_name)
    elif pair_kind == "open_categorical":
        merged = _merge_open_categorical(a, b, merged_name=winner_name)
    else:
        # Defensive — _classify_pair should have caught everything above
        raise RuntimeError(f"Unhandled pair_kind: {pair_kind}")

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

    # Phase 4b.2 dispatch on belief-pair classification
    pair_kind = _classify_pair(a, b)

    if pair_kind == "cross_type":
        raise ValueError(
            f"Cannot merge {type(a).__name__} with {type(b).__name__} — "
            f"types changed between propose and apply (race condition)."
        )

    if pair_kind == "plain_gaussian":
        raise ValueError(
            f"Cannot merge plain (non-NIG) Gaussian beliefs — types "
            f"changed between propose and apply (race condition)."
        )

    winner_name = proposal.winner_name
    loser_name = proposal.loser_name

    if pair_kind == "nig":
        merged = _merge_nig(a, b, merged_name=winner_name)
    elif pair_kind == "categorical":
        merged = _merge_categorical(a, b, merged_name=winner_name)
    elif pair_kind == "open_categorical":
        merged = _merge_open_categorical(a, b, merged_name=winner_name)
    else:
        raise RuntimeError(f"Unhandled pair_kind: {pair_kind}")
    # Audit trail: which originals contributed to this merged belief.
    merged.merged_from = [name_a, name_b]

    # Remove originals, add merged. Order matters: remove both before adding
    # so we don't trip on a name collision when winner_name == name_a.
    del net.beliefs[name_a]
    del net.beliefs[name_b]
    net.beliefs[winner_name] = merged

    return merged


# ============================================================
# Phase 4b.3 — bmr_sweep: automated merge passes
# ============================================================
#
# Walks the network, identifies likely-redundant pairs (by embedding
# similarity + random fallback), evaluates each via propose_merge,
# applies accepted merges, rewrites graph edges so neighbors of the
# merged-away belief follow the survivor.
#
# This is what turns BMR from a manual single-merge tool into a
# self-maintaining pass that can run periodically over a growing
# network.


# Default number of random pairs to evaluate per sweep, in addition
# to embedding-targeted candidates. Catches non-obvious merges that
# embedding similarity might miss.
DEFAULT_RANDOM_K = 5


@dataclass
class BMRSweepResult:
    """The output of bmr_sweep().

    Attributes:
        n_candidates_evaluated: total candidate pairs we tried
        n_merges_applied: how many actually merged
        n_rejected: how many failed the F-decrease + epsilon test
        n_skipped_stale: candidates that became stale mid-sweep
            (one of the names was already merged away)
        merges: list of (winner, loser, delta_f) tuples in apply order
    """
    n_candidates_evaluated: int
    n_merges_applied: int
    n_rejected: int
    n_skipped_stale: int
    merges: list


def _rewrite_edges_after_merge(
    net: BeliefNetwork,
    winner_name: str,
    loser_name: str,
) -> None:
    """Redirect any edges touching the loser to the winner.

    Algorithm:
      1. For every neighbor X of the loser:
         - Compute new edge weight: (existing winner-X edge if any) +
           (loser-X edge weight). Sum is correct because edges represent
           accumulated evidence of association; both originals contributed
           evidence to the same target.
         - Remove the loser-X edge (and its symmetric X-loser entry).
         - Add or update the winner-X edge.
      2. Drop any winner-winner edges that result (would be self-loops).

    Mutates the network in place. Called by bmr_sweep after apply_merge
    has already removed the loser belief from net.beliefs.
    """
    # Collect loser's neighbors before mutation (defensive copy)
    loser_neighbors = dict(net.edges.get(loser_name, {}))

    for neighbor, loser_weight in loser_neighbors.items():
        # Skip the edge to ourselves if it exists (shouldn't, but defensive)
        if neighbor == loser_name:
            continue

        # Self-loop check: if the neighbor IS the winner, dropping the
        # loser-winner edge means we don't preserve it as a self-loop on
        # the merged belief. NOTE: a future phase may promote this to a
        # "self-strength" property on the merged belief; for now drop.
        if neighbor == winner_name:
            # Just remove the loser->winner edges symmetrically
            if winner_name in net.edges.get(loser_name, {}):
                del net.edges[loser_name][winner_name]
            if loser_name in net.edges.get(winner_name, {}):
                del net.edges[winner_name][loser_name]
            continue

        # Get any existing winner-neighbor edge
        existing_winner_weight = net.edges.get(winner_name, {}).get(neighbor, 0.0)
        new_weight = existing_winner_weight + loser_weight

        # Set/update the symmetric winner<->neighbor edge
        if winner_name not in net.edges:
            net.edges[winner_name] = {}
        if neighbor not in net.edges:
            net.edges[neighbor] = {}
        net.edges[winner_name][neighbor] = new_weight
        net.edges[neighbor][winner_name] = new_weight

        # Remove the loser-neighbor edges
        if neighbor in net.edges.get(loser_name, {}):
            del net.edges[loser_name][neighbor]
        if loser_name in net.edges.get(neighbor, {}):
            del net.edges[neighbor][loser_name]

    # Clean up any remaining empty entry for the loser
    if loser_name in net.edges:
        del net.edges[loser_name]


def _find_merge_candidates(
    network,
    *,
    k_random: int = DEFAULT_RANDOM_K,
    seed=None,
) -> list:
    """Build the candidate pair list for a sweep.

    Two sources combined:
      1. Embedding-targeted: for each belief, its top-3 nearest neighbors
         (excluding itself). Most real merge candidates are close in
         embedding space.
      2. Random fallback: K random pairs from the full belief list.
         Catches non-obvious merges the embedding-targeted pass might miss.

    Returns a list of (name_a, name_b) tuples with name_a < name_b
    (alphabetical canonical ordering for dedup).
    """
    net = _resolve_network(network)
    rng = random.Random(seed) if seed is not None else random.Random()

    names = list(net.beliefs.keys())
    if len(names) < 2:
        return []

    candidates = set()

    # ---- 1. Embedding-targeted (top-3 per belief) ----
    # Use BeliefRetriever if we have a HierarchicalNetwork; otherwise
    # build a one-shot retriever wrapper. For raw BeliefNetwork without
    # the retriever cache, we fall back to comparing canonical_text /
    # name embeddings via the open_categorical _encode_one helper.
    try:
        from brain.llm.belief_retrieval import BeliefRetriever

        # If we have a HierarchicalNetwork, use its lazy retriever
        if isinstance(network, HierarchicalNetwork):
            retriever = network._get_retriever()
            for name in names:
                matches = retriever.find(question=name, top_k=4)  # +1 for self
                for m in matches:
                    if m.name != name:
                        a, b = sorted([name, m.name])
                        candidates.add((a, b))
        else:
            # Raw BeliefNetwork — encode names directly with the same
            # encoder OpenCategoricalBelief uses, then compute pairwise
            # similarity. O(N^2) on names but only run once per sweep.
            name_embeddings = {n: _encode_one(n) for n in names}
            for name in names:
                emb = name_embeddings[name]
                # Find top-3 by similarity (excluding self)
                sims = []
                for other in names:
                    if other == name:
                        continue
                    sim = _cosine(emb, name_embeddings[other])
                    sims.append((sim, other))
                sims.sort(reverse=True)
                for _, other in sims[:3]:
                    a, b = sorted([name, other])
                    candidates.add((a, b))
    except ImportError:
        # BeliefRetriever not available; skip embedding-targeted phase
        pass

    # ---- 2. Random fallback ----
    if k_random > 0 and len(names) >= 2:
        for _ in range(k_random):
            a, b = rng.sample(names, 2)
            a, b = sorted([a, b])
            candidates.add((a, b))

    return list(candidates)


def bmr_sweep(
    network,
    *,
    k_random: int = DEFAULT_RANDOM_K,
    epsilon: float = DEFAULT_F_EPSILON,
    seed=None,
) -> BMRSweepResult:
    """Run a single BMR sweep over the network.

    For each candidate pair:
      - propose_merge: compute ΔF
      - if accepted: apply_merge + rewrite edges
      - if stale (a name was already merged away): skip
      - if rejected (ΔF didn't pass threshold): count and continue

    Cross-type pairs and plain-Gaussian pairs are NOT proposed —
    candidates are only kept if they're the same belief type. Random
    sampling can produce mismatched-type pairs; those get filtered out
    before propose_merge to avoid spamming ValueError.

    Args:
        network: BeliefNetwork or HierarchicalNetwork
        k_random: number of random fallback pairs (default 5)
        epsilon: minimum F-decrease to accept (default 0.1)
        seed: random seed for reproducibility

    Returns:
        BMRSweepResult with full audit data
    """
    if isinstance(network, (list, tuple, set)):
        if len(network) == 0:
            return BMRSweepResult(
                n_candidates_evaluated=0,
                n_merges_applied=0,
                n_rejected=0,
                n_skipped_stale=0,
                merges=[],
            )
        raise TypeError(f"Unknown network type: {type(network).__name__}")

    net = _resolve_network(network)
    candidates = _find_merge_candidates(network, k_random=k_random, seed=seed)

    n_evaluated = 0
    n_applied = 0
    n_rejected = 0
    n_skipped_stale = 0
    merges = []

    for name_a, name_b in candidates:
        # Stale check — a previous merge in this sweep may have removed
        # one of these names. Skip cleanly.
        if name_a not in net.beliefs or name_b not in net.beliefs:
            n_skipped_stale += 1
            continue

        # Type-pair filter — skip pairs that propose_merge would refuse.
        # Avoids ValueError noise in the sweep for random pairs that
        # happened to be cross-type.
        a = net.beliefs[name_a]
        b = net.beliefs[name_b]
        kind = _classify_pair(a, b)
        if kind in ("cross_type", "plain_gaussian"):
            n_skipped_stale += 1  # treated as stale — sweep can't merge these
            continue

        n_evaluated += 1
        try:
            proposal = propose_merge(network, name_a, name_b, epsilon=epsilon)
        except (ValueError, NotImplementedError):
            # Defensive: should be filtered by _classify_pair above, but
            # in case anything slips through, count as stale.
            n_skipped_stale += 1
            continue

        if proposal.accepted:
            apply_merge(network, proposal)
            _rewrite_edges_after_merge(
                net, proposal.winner_name, proposal.loser_name
            )
            n_applied += 1
            merges.append((
                proposal.winner_name,
                proposal.loser_name,
                proposal.delta_f,
            ))
        else:
            n_rejected += 1

    return BMRSweepResult(
        n_candidates_evaluated=n_evaluated,
        n_merges_applied=n_applied,
        n_rejected=n_rejected,
        n_skipped_stale=n_skipped_stale,
        merges=merges,
    )
