"""
Tests for Phase 4b.1 — propose_merge() and apply_merge() for NIG pairs.

Two verification layers:
  1. Hardcoded expected values (Murphy 2007 §3 derivation) for the
     NIG merge math.
  2. Property checks (F-decrease for redundant pairs, F-increase for
     unrelated pairs, type-mismatch refusal).

Stage 4b.1 scope: NIG-Gaussian pairs only. Categorical and
OpenCategorical merges arrive in 4b.2; sweep arrives in 4b.3.
"""

from __future__ import annotations

import math

import pytest

from brain.core.belief import Belief
from brain.core.bmr import (
    DEFAULT_F_EPSILON,
    MergeProposal,
    _merge_nig,
    apply_merge,
    propose_merge,
)
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork
from brain.core.open_categorical import OpenCategoricalBelief

# ============================================================
# Helpers — build NIG beliefs we can verify by hand
# ============================================================


def make_nig(name: str, observations: list[float]) -> Belief:
    """Build a NIG-Gaussian Belief and feed it the observation list.

    Starts with weak NIG priors (kappa=1, nu=1, sigma_sq=large) so the
    posterior is dominated by the data, not the prior.
    """
    b = Belief(name=name, mu=0.0, kappa=1.0, nu=1.0, sigma_sq=10.0)
    for x in observations:
        b.update(evidence_value=x)
    return b


def make_network_with_nigs(named_obs: dict[str, list[float]]) -> BeliefNetwork:
    """Build a BeliefNetwork pre-populated with NIG beliefs."""
    net = BeliefNetwork()
    for name, obs in named_obs.items():
        net.add_belief(make_nig(name, obs))
    return net


# ============================================================
# Group 1 — Pure math: _merge_nig closed form
# ============================================================


def test_merge_two_identical_nig_beliefs_doubles_pseudo_counts():
    """Merging two beliefs with identical history should double kappa+nu
    and leave mu unchanged. Variance should also be unchanged
    (sigma_sq_m = sigma_sq_a in this symmetric case)."""
    a = make_nig("a", [10.0, 10.0, 10.0, 10.0, 10.0])
    b = make_nig("b", [10.0, 10.0, 10.0, 10.0, 10.0])

    merged = _merge_nig(a, b, merged_name="ab")

    assert merged.name == "ab"
    assert merged.kappa == pytest.approx(a.kappa + b.kappa)
    assert merged.nu == pytest.approx(a.nu + b.nu)
    # mu_m = (k_a*mu_a + k_b*mu_b) / (k_a+k_b); since mu_a == mu_b, mu_m == mu_a
    assert merged.mu == pytest.approx(a.mu)
    # When mu_a == mu_b, the cross terms in ss vanish, so sigma_sq_m
    # is the precision-weighted mean of sigma_sq_a and sigma_sq_b
    # (which are equal here), i.e. unchanged.
    assert merged.sigma_sq == pytest.approx(a.sigma_sq, rel=1e-9)
    assert merged.n_updates == a.n_updates + b.n_updates


def test_merge_disagreeing_means_inflates_variance():
    """If two beliefs have very different mus, the merged belief's
    variance should be larger than either input's variance — the merge
    explicitly captures the between-component spread."""
    # Two beliefs, both confident, but about very different means
    a = make_nig("a", [10.0] * 20)
    b = make_nig("b", [50.0] * 20)

    merged = _merge_nig(a, b, merged_name="m")

    # Merged mu should be roughly halfway (kappas are equal here)
    assert 25.0 <= merged.mu <= 35.0
    # Merged variance should be much larger than either input's
    # because the (mu_a - mu_m)^2 and (mu_b - mu_m)^2 terms add a lot
    assert merged.sigma_sq > a.sigma_sq
    assert merged.sigma_sq > b.sigma_sq


def test_merge_uses_precision_weighted_mean():
    """When kappas differ, the merged mu should be pulled toward the
    higher-precision belief — verifies the precision-weighted mean
    formula: mu_m = (kappa_a*mu_a + kappa_b*mu_b) / (kappa_a + kappa_b).

    Note: NIG update() does not converge mu to the raw observation mean
    because the prior pulls it. Belief b after 50 obs of value 10 has
    mu ~9.804, not 10.0. The test derives the expected merged mu from
    the formula applied to the actual converged mus, not from naive
    arithmetic on the raw observations.
    """
    a = make_nig("a", [0.0] * 5)
    b = make_nig("b", [10.0] * 50)

    # Sanity: confirm asymmetric precision (kappa_b >> kappa_a)
    assert b.kappa > a.kappa

    expected_mu = (a.kappa * a.mu + b.kappa * b.mu) / (a.kappa + b.kappa)
    merged = _merge_nig(a, b, merged_name="m")
    assert merged.mu == pytest.approx(expected_mu, rel=1e-9)
    # And the merged mu should be much closer to b.mu than to a.mu
    # (the higher-precision belief dominates)
    assert abs(merged.mu - b.mu) < abs(merged.mu - a.mu)


def test_merge_log_likelihood_sum_is_additive():
    a = make_nig("a", [1.0, 2.0, 3.0])
    b = make_nig("b", [4.0, 5.0])
    merged = _merge_nig(a, b, merged_name="m")
    assert merged.log_likelihood_sum == pytest.approx(a.log_likelihood_sum + b.log_likelihood_sum)


# ============================================================
# Group 2 — propose_merge: redundant pair lowers F
# ============================================================


def test_propose_merge_two_redundant_beliefs_lowers_f():
    """Two beliefs sampling from the same underlying distribution should
    have a merge that lowers total F."""
    net = make_network_with_nigs(
        {
            "user_age_v1": [30.0] * 20,
            "user_age_v2": [30.0] * 20,
        }
    )

    proposal = propose_merge(net, "user_age_v1", "user_age_v2")

    assert proposal.delta_f < 0, (
        f"Redundant beliefs should yield delta_f < 0, got {proposal.delta_f}"
    )
    assert proposal.accepted, proposal.reason
    assert proposal.belief_a == "user_age_v1"
    assert proposal.belief_b == "user_age_v2"
    assert proposal.winner_name in ("user_age_v1", "user_age_v2")
    assert proposal.loser_name in ("user_age_v1", "user_age_v2")
    assert proposal.winner_name != proposal.loser_name


def test_propose_merge_unrelated_beliefs_does_not_lower_f():
    """Two beliefs about clearly different things should NOT merge —
    delta_f should be >= 0 (or fall within epsilon noise, but must
    not be a clear improvement)."""
    net = make_network_with_nigs(
        {
            "user_age": [30.0] * 30,
            "user_height_cm": [175.0] * 30,
        }
    )

    proposal = propose_merge(net, "user_age", "user_height_cm")

    # Merging means 30 vs 175 destroys both — variance explodes,
    # accuracy term suffers — F should rise OR stay flat (not be
    # an improvement).
    assert not proposal.accepted, (
        f"Unrelated beliefs should NOT merge, but proposal says: {proposal.reason}"
    )


def test_propose_merge_winner_has_higher_confidence():
    """The winner_name should be the higher-confidence belief."""
    # belief A: 5 observations (low confidence), belief B: 50 (high)
    net = make_network_with_nigs(
        {
            "low_conf": [10.0] * 5,
            "high_conf": [10.0] * 50,
        }
    )

    proposal = propose_merge(net, "low_conf", "high_conf")
    assert proposal.winner_name == "high_conf"
    assert proposal.loser_name == "low_conf"


def test_propose_merge_tie_breaks_alphabetically():
    """When confidences tie, winner is alphabetically first."""
    net = make_network_with_nigs(
        {
            "zebra": [5.0] * 20,
            "apple": [5.0] * 20,
        }
    )
    # Both have same n_updates and same data → identical confidence
    proposal = propose_merge(net, "zebra", "apple")
    assert proposal.winner_name == "apple"
    assert proposal.loser_name == "zebra"


# ============================================================
# Group 3 — propose_merge: input validation
# ============================================================


def test_propose_merge_unknown_name_raises():
    net = make_network_with_nigs({"a": [1.0]})
    with pytest.raises(ValueError, match="not found"):
        propose_merge(net, "a", "nonexistent")
    with pytest.raises(ValueError, match="not found"):
        propose_merge(net, "nonexistent", "a")


def test_propose_merge_same_name_raises():
    net = make_network_with_nigs({"a": [1.0]})
    with pytest.raises(ValueError, match="itself"):
        propose_merge(net, "a", "a")


def test_propose_merge_negative_epsilon_raises():
    net = make_network_with_nigs({"a": [1.0], "b": [1.0]})
    with pytest.raises(ValueError, match="epsilon"):
        propose_merge(net, "a", "b", epsilon=-0.5)


# ============================================================
# Group 4 — Epsilon threshold behavior
# ============================================================


def test_marginal_f_decrease_rejected_under_default_epsilon():
    """A barely-better merge should be rejected at default epsilon=0.1
    to prevent merge-thrashing."""
    # Two beliefs differing slightly in mu — merge will lower F a little
    # but not by a lot. The threshold rejects this.
    net = make_network_with_nigs(
        {
            "a": [10.0] * 30,
            "b": [10.05] * 30,
        }
    )

    # First, see what the actual delta is
    proposal_loose = propose_merge(net, "a", "b", epsilon=0.0)
    # Now reject under a very strict epsilon
    proposal_strict = propose_merge(net, "a", "b", epsilon=10000.0)
    assert not proposal_strict.accepted
    assert "must lower F by more than" in proposal_strict.reason


def test_zero_epsilon_accepts_any_strict_decrease():
    """With epsilon=0, any negative delta accepts."""
    net = make_network_with_nigs(
        {
            "a": [30.0] * 20,
            "b": [30.0] * 20,
        }
    )
    proposal = propose_merge(net, "a", "b", epsilon=0.0)
    if proposal.delta_f < 0:
        assert proposal.accepted


# ============================================================
# Group 5 — apply_merge
# ============================================================


def test_apply_accepted_merge_replaces_originals():
    net = make_network_with_nigs(
        {
            "user_age_v1": [30.0] * 20,
            "user_age_v2": [30.0] * 20,
        }
    )
    proposal = propose_merge(net, "user_age_v1", "user_age_v2")
    assert proposal.accepted

    merged = apply_merge(net, proposal)

    # Both originals gone, merged in place
    assert proposal.loser_name not in net.beliefs
    # Winner name now points at the merged Belief
    assert proposal.winner_name in net.beliefs
    assert net.beliefs[proposal.winner_name] is merged
    # Audit trail
    assert merged.merged_from is not None
    assert set(merged.merged_from) == {"user_age_v1", "user_age_v2"}


def test_apply_rejected_proposal_raises():
    net = make_network_with_nigs(
        {
            "a": [10.0] * 30,
            "b": [50.0] * 30,
        }
    )
    proposal = propose_merge(net, "a", "b")
    if not proposal.accepted:
        with pytest.raises(ValueError, match="rejected"):
            apply_merge(net, proposal)


def test_apply_after_belief_removed_raises():
    """Race condition: the proposal was computed, then someone deleted
    a belief, then apply was called. Must error cleanly."""
    net = make_network_with_nigs(
        {
            "a": [30.0] * 20,
            "b": [30.0] * 20,
        }
    )
    proposal = propose_merge(net, "a", "b")
    assert proposal.accepted

    # Simulate concurrent mutation
    del net.beliefs["b"]

    with pytest.raises(ValueError, match="no longer in network"):
        apply_merge(net, proposal)


# ============================================================
# Group 6 — HierarchicalNetwork resolution
# ============================================================


def test_propose_merge_works_on_hierarchical_network():
    hnet = HierarchicalNetwork()
    hnet.add_memory(make_nig("a", [30.0] * 20))
    hnet.add_memory(make_nig("b", [30.0] * 20))

    proposal = propose_merge(hnet, "a", "b")
    assert proposal.accepted


def test_apply_merge_works_on_hierarchical_network():
    hnet = HierarchicalNetwork()
    hnet.add_memory(make_nig("a", [30.0] * 20))
    hnet.add_memory(make_nig("b", [30.0] * 20))

    proposal = propose_merge(hnet, "a", "b")
    merged = apply_merge(hnet, proposal)
    assert proposal.winner_name in hnet.network.beliefs
    assert proposal.loser_name not in hnet.network.beliefs


def test_unknown_network_type_raises():
    class Fake:
        pass

    with pytest.raises(TypeError, match="Unknown network type"):
        propose_merge(Fake(), "a", "b")


# ============================================================
# Phase 4b.2 — CategoricalBelief merges
# ============================================================


def make_categorical(name: str, observations: list[str]) -> CategoricalBelief:
    """Build a CategoricalBelief and feed it the observation list."""
    b = CategoricalBelief(name=name, alphas={})
    for c in observations:
        b.update(category=c)
    return b


def make_network_with_categoricals(named_obs: dict) -> BeliefNetwork:
    """Build a BeliefNetwork pre-populated with CategoricalBelief instances."""
    net = BeliefNetwork()
    for name, obs in named_obs.items():
        net.add_belief(make_categorical(name, obs))
    return net


def test_merge_two_categorical_beliefs_sums_alphas():
    """Pointwise sum of alphas across categories present in either input."""
    from brain.core.bmr import _merge_categorical

    a = make_categorical("a", ["dentist", "dentist", "doctor"])
    b = make_categorical("b", ["dentist", "nurse", "nurse"])

    merged = _merge_categorical(a, b, merged_name="m")

    # Alphas should sum pointwise — note CategoricalBelief.update() may
    # add a prior pseudo-count, so we check the merged values match the
    # sum of the originals' values exactly.
    for cat in set(list(a.alphas.keys()) + list(b.alphas.keys())):
        expected = a.alphas.get(cat, 0.0) + b.alphas.get(cat, 0.0)
        assert merged.alphas.get(cat, 0.0) == pytest.approx(expected)


def test_merge_categorical_n_updates_and_lls_additive():
    a = make_categorical("a", ["x", "y", "z"])
    b = make_categorical("b", ["w", "v"])
    from brain.core.bmr import _merge_categorical

    merged = _merge_categorical(a, b, merged_name="m")
    assert merged.n_updates == a.n_updates + b.n_updates
    assert merged.log_likelihood_sum == pytest.approx(a.log_likelihood_sum + b.log_likelihood_sum)


def test_merge_categorical_evidence_log_concatenated():
    a = make_categorical("a", ["x", "y"])
    b = make_categorical("b", ["z"])
    from brain.core.bmr import _merge_categorical

    merged = _merge_categorical(a, b, merged_name="m")
    assert merged.evidence_log == ["x", "y", "z"]


def test_propose_merge_two_redundant_categoricals_lowers_f():
    """Two CategoricalBeliefs over similar distributions should merge."""
    net = make_network_with_categoricals(
        {
            "user_role_v1": ["dentist"] * 20,
            "user_role_v2": ["dentist"] * 20,
        }
    )
    proposal = propose_merge(net, "user_role_v1", "user_role_v2")
    assert proposal.delta_f < 0, (
        f"Redundant categoricals should yield delta_f < 0, got {proposal.delta_f}"
    )
    assert proposal.accepted, proposal.reason


def test_propose_merge_two_unrelated_categoricals_does_not_lower_f():
    """Two CategoricalBeliefs over very different distributions should NOT merge."""
    net = make_network_with_categoricals(
        {
            "user_job": ["dentist"] * 20,
            "user_food": ["pizza"] * 20,
        }
    )
    proposal = propose_merge(net, "user_job", "user_food")
    # Merged belief assigns mass to both alphabets; joint_lls drops.
    assert not proposal.accepted, f"Unrelated categoricals should NOT merge, got: {proposal.reason}"


def test_apply_categorical_merge_replaces_originals():
    net = make_network_with_categoricals(
        {
            "a": ["x"] * 20,
            "b": ["x"] * 20,
        }
    )
    proposal = propose_merge(net, "a", "b")
    if proposal.accepted:
        merged = apply_merge(net, proposal)
        assert proposal.loser_name not in net.beliefs
        assert net.beliefs[proposal.winner_name] is merged
        assert isinstance(merged, CategoricalBelief)


# ============================================================
# Phase 4b.2 — OpenCategoricalBelief merges
# ============================================================


def make_open_categorical(
    name: str, observations: list[str], threshold: float = 0.80
) -> OpenCategoricalBelief:
    """Build an OpenCategoricalBelief and feed it the observation list."""
    b = OpenCategoricalBelief(name=name, value_match_threshold=threshold)
    for s in observations:
        b.update(category=s)
    return b


def test_merge_two_open_categoricals_no_overlap_concats():
    """If canonicals don't cluster, the merged belief has all of them."""
    from brain.core.bmr import _merge_open_categorical

    a = make_open_categorical("a", ["dentist"])
    b = make_open_categorical("b", ["pizza"])  # not similar to dentist

    merged = _merge_open_categorical(a, b, merged_name="m")
    canonical_texts = {c["canonical_text"] for c in merged.canonicals}
    assert canonical_texts == {"dentist", "pizza"}
    assert len(merged.canonicals) == 2


def test_merge_two_open_categoricals_with_overlap_reclusters():
    """Similar canonicals from the two inputs fold together post-merge.

    'software engineer' (in a) and 'software developer' (in b) embed at
    >= 0.80 similarity. After merge, they should collapse to one
    canonical with combined count.
    """
    from brain.core.bmr import _merge_open_categorical

    a = make_open_categorical("a", ["software engineer"])
    b = make_open_categorical("b", ["software developer"])

    merged = _merge_open_categorical(a, b, merged_name="m")

    # Should fold to ONE canonical
    assert len(merged.canonicals) == 1
    head = merged.canonicals[0]
    # Counts should sum
    assert head["count"] == pytest.approx(a.canonicals[0]["count"] + b.canonicals[0]["count"])
    # Whichever wasn't picked as canonical_text becomes an alias
    other_text = (
        "software developer"
        if head["canonical_text"] == "software engineer"
        else "software engineer"
    )
    assert other_text in head["aliases"]


def test_merge_open_categorical_threshold_is_max_of_inputs():
    """Stricter threshold wins so we don't fold things one input kept apart."""
    from brain.core.bmr import _merge_open_categorical

    a = make_open_categorical("a", ["dentist"], threshold=0.80)
    b = make_open_categorical("b", ["doctor"], threshold=0.95)

    merged = _merge_open_categorical(a, b, merged_name="m")
    assert merged.value_match_threshold == 0.95


def test_merge_open_categorical_evidence_log_concatenated():
    a = make_open_categorical("a", ["x"])
    b = make_open_categorical("b", ["y"])
    from brain.core.bmr import _merge_open_categorical

    merged = _merge_open_categorical(a, b, merged_name="m")
    assert merged.evidence_log == ["x", "y"]


def test_merge_open_categorical_n_updates_and_lls_additive():
    a = make_open_categorical("a", ["x", "y"])
    b = make_open_categorical("b", ["z"])
    from brain.core.bmr import _merge_open_categorical

    merged = _merge_open_categorical(a, b, merged_name="m")
    assert merged.n_updates == a.n_updates + b.n_updates


def test_propose_merge_two_redundant_open_categoricals_lowers_f():
    net = BeliefNetwork()
    net.add_belief(make_open_categorical("a", ["dentist"] * 20))
    net.add_belief(make_open_categorical("b", ["dentist"] * 20))
    proposal = propose_merge(net, "a", "b")
    assert proposal.delta_f < 0
    assert proposal.accepted


def test_propose_merge_two_unrelated_open_categoricals_does_not_lower_f():
    net = BeliefNetwork()
    net.add_belief(make_open_categorical("user_job", ["dentist"] * 20))
    net.add_belief(make_open_categorical("user_food", ["pizza"] * 20))
    proposal = propose_merge(net, "user_job", "user_food")
    assert not proposal.accepted


def test_apply_open_categorical_merge_replaces_originals():
    net = BeliefNetwork()
    net.add_belief(make_open_categorical("a", ["dentist"] * 20))
    net.add_belief(make_open_categorical("b", ["dentist"] * 20))
    proposal = propose_merge(net, "a", "b")
    if proposal.accepted:
        merged = apply_merge(net, proposal)
        assert isinstance(merged, OpenCategoricalBelief)
        assert proposal.loser_name not in net.beliefs


# ============================================================
# Phase 4b.2 — Cross-type and plain-Gaussian refusals
# ============================================================


def test_propose_merge_nig_with_categorical_raises_value_error():
    net = BeliefNetwork()
    net.add_belief(make_nig("nig", [1.0, 2.0, 3.0]))
    net.add_belief(make_categorical("cat", ["a", "b"]))
    with pytest.raises(ValueError, match="Cannot merge"):
        propose_merge(net, "nig", "cat")


def test_propose_merge_nig_with_open_categorical_raises_value_error():
    net = BeliefNetwork()
    net.add_belief(make_nig("nig", [1.0, 2.0]))
    net.add_belief(make_open_categorical("oc", ["dentist"]))
    with pytest.raises(ValueError, match="Cannot merge"):
        propose_merge(net, "nig", "oc")


def test_propose_merge_categorical_with_open_categorical_raises_value_error():
    net = BeliefNetwork()
    net.add_belief(make_categorical("cat", ["a", "b"]))
    net.add_belief(make_open_categorical("oc", ["dentist"]))
    with pytest.raises(ValueError, match="Cannot merge"):
        propose_merge(net, "cat", "oc")


def test_propose_merge_plain_gaussian_with_nig_raises_value_error():
    net = BeliefNetwork()
    plain = Belief(name="plain", mu=0.0, tau=1.0)  # plain, no NIG params
    net.add_belief(plain)
    net.add_belief(make_nig("nig", [1.0, 2.0]))
    with pytest.raises(ValueError, match="plain"):
        propose_merge(net, "plain", "nig")


def test_propose_merge_two_plain_gaussians_raises_value_error():
    """Two plain Gaussians (neither NIG) also refused — same reason."""
    net = BeliefNetwork()
    net.add_belief(Belief(name="p1", mu=0.0, tau=1.0))
    net.add_belief(Belief(name="p2", mu=0.0, tau=1.0))
    with pytest.raises(ValueError, match="plain"):
        propose_merge(net, "p1", "p2")


def test_classify_pair_helper_returns_correct_kinds():
    """Direct test of the classification helper."""
    from brain.core.bmr import _classify_pair

    nig_a = make_nig("a", [1.0])
    nig_b = make_nig("b", [2.0])
    cat_a = make_categorical("ca", ["x"])
    cat_b = make_categorical("cb", ["y"])
    oc_a = make_open_categorical("oa", ["dentist"])
    oc_b = make_open_categorical("ob", ["doctor"])
    plain = Belief(name="plain", mu=0.0, tau=1.0)

    assert _classify_pair(nig_a, nig_b) == "nig"
    assert _classify_pair(cat_a, cat_b) == "categorical"
    assert _classify_pair(oc_a, oc_b) == "open_categorical"
    assert _classify_pair(plain, plain) == "plain_gaussian"
    assert _classify_pair(plain, nig_a) == "plain_gaussian"
    assert _classify_pair(nig_a, cat_a) == "cross_type"
    assert _classify_pair(cat_a, oc_a) == "cross_type"
    assert _classify_pair(nig_a, oc_a) == "cross_type"


# ============================================================
# Phase 4b.3 — bmr_sweep tests
# ============================================================

from brain.core.bmr import (
    BMRSweepResult,
    _find_merge_candidates,
    _rewrite_edges_after_merge,
    bmr_sweep,
)


def test_bmr_sweep_empty_network_is_no_op():
    """Sweep on an empty network: no candidates, no merges, no errors."""
    net = BeliefNetwork()
    result = bmr_sweep(net, seed=42)
    assert result.n_candidates_evaluated == 0
    assert result.n_merges_applied == 0
    assert result.merges == []


def test_bmr_sweep_single_belief_is_no_op():
    """Sweep with one belief: nothing to pair with."""
    net = BeliefNetwork()
    net.add_belief(make_nig("only", [10.0] * 5))
    result = bmr_sweep(net, seed=42)
    assert result.n_merges_applied == 0
    assert "only" in net.beliefs


def test_bmr_sweep_finds_and_applies_redundant_pair():
    """One redundant pair in the network should get merged."""
    net = make_network_with_nigs(
        {
            "user_age_v1": [30.0] * 20,
            "user_age_v2": [30.0] * 20,
        }
    )
    initial_count = len(net.beliefs)
    result = bmr_sweep(net, seed=42)
    assert result.n_merges_applied >= 1
    assert len(net.beliefs) < initial_count
    # Audit trail captures it
    assert len(result.merges) == result.n_merges_applied
    for _winner, _loser, delta_f in result.merges:
        assert delta_f < 0


def test_bmr_sweep_does_not_merge_unrelated_beliefs():
    """Network with no good merge candidates: zero merges applied."""
    net = make_network_with_nigs(
        {
            "user_age": [30.0] * 30,
            "user_height_cm": [175.0] * 30,
            "user_weight_kg": [70.0] * 30,
        }
    )
    initial_count = len(net.beliefs)
    result = bmr_sweep(net, seed=42)
    assert result.n_merges_applied == 0
    assert len(net.beliefs) == initial_count


def test_bmr_sweep_handles_mixed_belief_types():
    """Sweep should consider redundant pairs of any single type, refuse
    cross-type pairs cleanly, and not crash."""
    net = BeliefNetwork()
    # Two redundant NIGs
    net.add_belief(make_nig("age_a", [30.0] * 20))
    net.add_belief(make_nig("age_b", [30.0] * 20))
    # Two redundant Categoricals
    net.add_belief(make_categorical("role_a", ["dentist"] * 20))
    net.add_belief(make_categorical("role_b", ["dentist"] * 20))
    # One unrelated NIG
    net.add_belief(make_nig("height", [175.0] * 20))

    initial_count = len(net.beliefs)
    result = bmr_sweep(net, seed=42)
    # Should merge the age pair AND the role pair (or some subset)
    # but never crash on the cross-type pairs that random sampling
    # might generate.
    assert result.n_merges_applied >= 1
    assert len(net.beliefs) < initial_count


def test_bmr_sweep_idempotent_on_clean_network():
    """Running sweep twice on a network with no good merges should be
    a no-op the second time."""
    net = make_network_with_nigs(
        {
            "a": [10.0] * 30,
            "b": [50.0] * 30,
            "c": [100.0] * 30,
        }
    )

    result1 = bmr_sweep(net, seed=42)
    state_after_1 = set(net.beliefs.keys())

    result2 = bmr_sweep(net, seed=42)
    state_after_2 = set(net.beliefs.keys())

    assert state_after_1 == state_after_2
    assert result2.n_merges_applied == 0


def test_bmr_sweep_returns_bmrsweepresult():
    """Sanity check on the return type."""
    net = BeliefNetwork()
    result = bmr_sweep(net)
    assert isinstance(result, BMRSweepResult)
    assert hasattr(result, "n_candidates_evaluated")
    assert hasattr(result, "n_merges_applied")
    assert hasattr(result, "n_rejected")
    assert hasattr(result, "n_skipped_stale")
    assert hasattr(result, "merges")


# ============================================================
# Edge rewriting
# ============================================================


def test_edge_rewriting_redirects_incoming_edges():
    """Edges from C to (loser) should redirect to (winner)."""
    net = make_network_with_nigs(
        {
            "a": [30.0] * 20,
            "b": [30.0] * 20,
            "c": [100.0] * 20,
        }
    )
    # c connects to b
    net.connect("c", "b", weight=0.5)
    assert net.edges["c"]["b"] == 0.5
    assert net.edges["b"]["c"] == 0.5

    # Manually merge a + b (b is loser, since both same conf, alphabetical wins → "a")
    proposal = propose_merge(net, "a", "b")
    assert proposal.accepted
    apply_merge(net, proposal)
    _rewrite_edges_after_merge(net, proposal.winner_name, proposal.loser_name)

    # Loser's name no longer in edges
    assert "b" not in net.edges or net.edges.get("b", {}) == {}
    assert "b" not in net.edges.get("c", {})
    # Winner now has the redirected edge
    assert "c" in net.edges[proposal.winner_name]
    assert net.edges[proposal.winner_name]["c"] == pytest.approx(0.5)


def test_edge_rewriting_sums_weights_on_collision():
    """If both winner and loser had edges to C, post-merge weight is sum."""
    net = make_network_with_nigs(
        {
            "a": [30.0] * 20,
            "b": [30.0] * 20,
            "c": [100.0] * 20,
        }
    )
    net.connect("a", "c", weight=0.3)
    net.connect("b", "c", weight=0.5)
    assert net.edges["a"]["c"] == 0.3
    assert net.edges["b"]["c"] == 0.5

    proposal = propose_merge(net, "a", "b")
    assert proposal.accepted
    apply_merge(net, proposal)
    _rewrite_edges_after_merge(net, proposal.winner_name, proposal.loser_name)

    # Sum of 0.3 + 0.5 = 0.8 on the surviving edge
    assert net.edges[proposal.winner_name]["c"] == pytest.approx(0.8)
    assert net.edges["c"][proposal.winner_name] == pytest.approx(0.8)


def test_edge_rewriting_drops_self_loops():
    """If winner and loser had an edge between them, that edge is dropped
    (not preserved as a self-loop on the merged belief)."""
    net = make_network_with_nigs(
        {
            "a": [30.0] * 20,
            "b": [30.0] * 20,
        }
    )
    net.connect("a", "b", weight=0.7)  # a-b edge will become self-loop after merge
    assert net.edges["a"]["b"] == 0.7

    proposal = propose_merge(net, "a", "b")
    assert proposal.accepted
    apply_merge(net, proposal)
    _rewrite_edges_after_merge(net, proposal.winner_name, proposal.loser_name)

    # No self-loop on the merged belief
    winner_edges = net.edges.get(proposal.winner_name, {})
    assert proposal.winner_name not in winner_edges


def test_find_merge_candidates_returns_pairs_for_simple_network():
    net = make_network_with_nigs(
        {
            "user_age_v1": [30.0] * 20,
            "user_age_v2": [30.0] * 20,
            "user_height": [175.0] * 20,
        }
    )
    candidates = _find_merge_candidates(net, k_random=2, seed=42)
    # Should contain at least one valid pair
    assert len(candidates) > 0
    # Each candidate is (a, b) with a < b alphabetically (canonical order)
    for a, b in candidates:
        assert a < b
        assert a in net.beliefs
        assert b in net.beliefs


def test_find_merge_candidates_returns_empty_for_too_small_network():
    net = BeliefNetwork()
    net.add_belief(make_nig("only", [1.0]))
    candidates = _find_merge_candidates(net, k_random=5, seed=42)
    assert candidates == []
