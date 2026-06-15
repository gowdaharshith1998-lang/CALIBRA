"""
Stage 4 — Network-level rollup queries.

Tests for calibrated_query_network: aggregate KNOW/UNCERTAIN/UNKNOWN
across groups of beliefs, by prefix, by explicit list, or by hierarchical layer.
"""

import math

import pytest

from brain.core.belief import Belief
from brain.core.calibration import (
    CONFIDENCE_CEILING,
    CONFIDENCE_FLOOR,
    CalibrationResult,
    KnowledgeState,
    NetworkCalibrationResult,
    calibrated_query_network,
)
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork


def _net_with_gaussians():
    net = BeliefNetwork()
    strong = Belief("function:auth.login", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(50):
        strong.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(strong)

    medium = Belief("function:auth.logout", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(3):
        medium.update(evidence_value=5.0, evidence_precision=1.0)
    net.add_belief(medium)

    empty = Belief("function:auth.signin", prior_mu=0.0, prior_tau=1e-9)
    net.add_belief(empty)

    other = Belief("function:db.query", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(50):
        other.update(evidence_value=7.0, evidence_precision=1.0)
    net.add_belief(other)

    return net


def _net_with_categoricals():
    net = BeliefNetwork()
    strong = CategoricalBelief("user:lang", alphas={"en": 1.0, "fr": 1.0, "de": 1.0})
    for _ in range(50):
        strong.update("en")
    net.add_belief(strong)

    medium = CategoricalBelief("user:tone", alphas={"formal": 1.0, "casual": 1.0})
    for _ in range(2):
        medium.update("casual")
    net.add_belief(medium)

    empty = CategoricalBelief("user:tz", alphas={"UTC": 1.0, "PST": 1.0, "EST": 1.0})
    net.add_belief(empty)

    return net


def _hierarchical_net():
    h = HierarchicalNetwork()
    m1 = Belief("memory:event_1", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(40):
        m1.update(evidence_value=3.0, evidence_precision=1.0)
    h.add_memory(m1)

    m2 = Belief("memory:event_2", prior_mu=0.0, prior_tau=1e-9)
    h.add_memory(m2)

    c1 = Belief("concept:routine", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        c1.update(evidence_value=2.5, evidence_precision=1.0)
    h.add_concept(c1)

    return h


class TestGroup14_InputValidation:
    def test_no_args_raises(self):
        net = BeliefNetwork()
        with pytest.raises(ValueError, match="exactly one"):
            calibrated_query_network(net)

    def test_two_args_raises(self):
        net = BeliefNetwork()
        with pytest.raises(ValueError, match="exactly one"):
            calibrated_query_network(net, prefix="x", belief_names=["y"])

    def test_three_args_raises(self):
        net = BeliefNetwork()
        with pytest.raises(ValueError, match="exactly one"):
            calibrated_query_network(net, prefix="x", belief_names=["y"], layer="memory")

    def test_layer_on_flat_network_raises(self):
        net = BeliefNetwork()
        with pytest.raises(TypeError, match="HierarchicalNetwork"):
            calibrated_query_network(net, layer="memory")

    def test_unknown_network_type_raises(self):
        with pytest.raises(TypeError, match="Unknown network type"):
            calibrated_query_network("not a network", prefix="x")


class TestGroup15_EmptyMatches:
    def test_prefix_matches_nothing(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="nonexistent:")
        assert result.state == KnowledgeState.UNKNOWN
        assert result.n_beliefs_matched == 0
        assert "no beliefs" in result.reasoning.lower()

    def test_belief_names_all_missing(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, belief_names=["a", "b", "c"])
        assert result.state == KnowledgeState.UNKNOWN
        assert result.n_beliefs_matched == 0
        assert result.n_beliefs_unknown == 3

    def test_empty_belief_names_list(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, belief_names=[])
        assert result.state == KnowledgeState.UNKNOWN
        assert result.n_beliefs_matched == 0


class TestGroup16_PrefixGaussian:
    def test_prefix_matches_three_beliefs(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        assert result.n_beliefs_matched == 3

    def test_prefix_excludes_non_matching(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        assert result.n_beliefs_matched == 3

    def test_prefix_breakdown_correct(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        assert result.n_beliefs_known + result.n_beliefs_uncertain + result.n_beliefs_unknown == 3
        assert result.n_beliefs_unknown >= 1

    def test_prefix_overall_state_is_uncertain(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        assert result.state == KnowledgeState.UNCERTAIN


class TestGroup17_PrefixCategorical:
    def test_prefix_matches_categoricals(self):
        net = _net_with_categoricals()
        result = calibrated_query_network(net, prefix="user:")
        assert result.n_beliefs_matched == 3

    def test_categorical_breakdown(self):
        net = _net_with_categoricals()
        result = calibrated_query_network(net, prefix="user:")
        assert result.n_beliefs_unknown >= 1
        assert result.n_beliefs_known >= 1


class TestGroup18_MixedTypes:
    def test_mixed_network(self):
        net = BeliefNetwork()
        g = Belief("mixed:gauss", prior_mu=0.0, prior_tau=1e-9)
        for _ in range(40):
            g.update(evidence_value=5.0, evidence_precision=1.0)
        net.add_belief(g)

        c = CategoricalBelief("mixed:cat", alphas={"a": 1.0, "b": 1.0})
        for _ in range(40):
            c.update("a")
        net.add_belief(c)

        result = calibrated_query_network(net, prefix="mixed:")
        assert result.n_beliefs_matched == 2
        assert result.state == KnowledgeState.KNOW


class TestGroup19_ExplicitList:
    def test_explicit_list_all_present(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(
            net,
            belief_names=["function:auth.login", "function:db.query"],
        )
        assert result.n_beliefs_matched == 2
        assert result.state == KnowledgeState.KNOW

    def test_explicit_list_mixed_present_missing(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(
            net,
            belief_names=["function:auth.login", "does_not_exist"],
        )
        assert result.n_beliefs_matched == 1
        assert result.n_beliefs_unknown == 1


class TestGroup20_LayerQueries:
    def test_memory_layer(self):
        h = _hierarchical_net()
        result = calibrated_query_network(h, layer="memory")
        assert result.n_beliefs_matched == 2

    def test_concept_layer(self):
        h = _hierarchical_net()
        result = calibrated_query_network(h, layer="concept")
        assert result.n_beliefs_matched == 1
        assert result.state == KnowledgeState.KNOW

    def test_unknown_layer_name(self):
        h = _hierarchical_net()
        with pytest.raises(ValueError, match="layer"):
            calibrated_query_network(h, layer="nonexistent")


class TestGroup21_WeightedAggregation:
    def test_high_evidence_belief_dominates(self):
        net = BeliefNetwork()
        big = Belief("w:big", prior_mu=0.0, prior_tau=1e-9)
        for _ in range(100):
            big.update(evidence_value=5.0, evidence_precision=1.0)
        net.add_belief(big)

        small = Belief("w:small", prior_mu=0.0, prior_tau=1e-9)
        small.update(evidence_value=5.0, evidence_precision=1.0)
        net.add_belief(small)

        result = calibrated_query_network(net, prefix="w:")
        assert result.confidence > CONFIDENCE_CEILING

    def test_unknowns_count_as_zero_weight(self):
        net = BeliefNetwork()
        k = Belief("z:known", prior_mu=0.0, prior_tau=1e-9)
        for _ in range(50):
            k.update(evidence_value=5.0, evidence_precision=1.0)
        net.add_belief(k)

        e1 = Belief("z:empty1", prior_mu=0.0, prior_tau=1e-9)
        e2 = Belief("z:empty2", prior_mu=0.0, prior_tau=1e-9)
        net.add_belief(e1)
        net.add_belief(e2)

        result = calibrated_query_network(net, prefix="z:")
        assert result.n_beliefs_matched == 3
        assert result.n_beliefs_known == 1
        assert result.n_beliefs_unknown == 2


class TestGroup22_ThresholdBoundaries:
    def test_result_carries_aggregated_free_energy(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        assert isinstance(result.free_energy, float)
        assert not math.isnan(result.free_energy)

    def test_reasoning_string_present(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        assert isinstance(result.reasoning, str)
        assert len(result.reasoning) > 0

    def test_result_repr(self):
        net = _net_with_gaussians()
        result = calibrated_query_network(net, prefix="function:auth.")
        r = repr(result)
        assert "NetworkCalibrationResult" in r
        assert result.state.value in r
