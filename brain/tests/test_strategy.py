"""Tests for ``brain.strategy`` heuristic recommendation layer."""

import pytest

from brain.affect.registry import AffectRegistry
from brain.core.network import BeliefNetwork
from brain.strategy.cost import estimate_cost
from brain.strategy.goal import Goal
from brain.strategy.goal_stack import GoalStack
from brain.strategy.path_health import path_dying
from brain.strategy.strategy_query import Recommendation, strategy_query
from brain.strategy.tractability import predict_tractability


def test_goal_dataclass_with_affect():
    g = Goal(id="g1", label="solve X", tags=("math",))
    assert g.id == "g1"
    assert g.tags == ("math",)


def test_goal_stack_prioritizes_by_valence_arousal_product():
    aff = AffectRegistry()
    aff.tag("a", 0.5, 0.2)
    aff.tag("b", 0.25, 0.8)
    stack = GoalStack()
    stack.push(Goal(id="a"))
    stack.push(Goal(id="b"))
    ordered = stack.prioritized(aff)
    # b: 0.25*0.8=0.2, a: 0.5*0.2=0.1 -> b first
    assert [g.id for g in ordered] == ["b", "a"]


def test_tractability_with_no_history_returns_neutral():
    net = BeliefNetwork()
    assert predict_tractability(net, Goal(id="x")) == pytest.approx(0.5)


def test_tractability_with_all_failures_returns_low():
    net = BeliefNetwork()
    net._tractability_history = [("x", False), ("x", False)]  # noqa: SLF001
    p = predict_tractability(net, Goal(id="x"))
    assert p < 0.4


def test_tractability_with_all_successes_returns_high():
    net = BeliefNetwork()
    net._tractability_history = [("y", True), ("y", True), ("y", True)]  # noqa: SLF001
    p = predict_tractability(net, Goal(id="y"))
    assert p > 0.75


def test_cost_estimator_uses_past_phase_durations():
    net = BeliefNetwork()
    net._phase_durations = [2.0, 4.0]  # noqa: SLF001
    assert estimate_cost(net, Goal(id="z")) == pytest.approx(3.0)


def test_path_health_detects_diminishing_eig():
    net = BeliefNetwork()
    net._eigen_progress = [10.0, 1.0]  # noqa: SLF001
    assert path_dying(net, Goal(id="z")) == pytest.approx(0.9)


def test_strategy_query_recommends_do_for_high_score():
    net = BeliefNetwork()
    aff = AffectRegistry()
    aff.tag("win", 1.0, 1.0)
    net.affect = aff  # noqa: SLF001
    net._tractability_history = [("win", True)] * 10  # noqa: SLF001
    net._phase_durations = [0.5]  # noqa: SLF001
    net._eigen_progress = [1.0, 0.95]  # noqa: SLF001
    r = strategy_query(net, Goal(id="win"))
    assert r.action == "do"
    assert isinstance(r, Recommendation)


def test_strategy_query_recommends_dont_for_low_score():
    net = BeliefNetwork()
    aff = AffectRegistry()
    aff.tag("lose", 0.01, 0.01)
    net.affect = aff  # noqa: SLF001
    net._tractability_history = [("lose", False)] * 10  # noqa: SLF001
    net._phase_durations = [100.0]  # noqa: SLF001
    net._eigen_progress = [1.0, 1.0]  # noqa: SLF001
    r = strategy_query(net, Goal(id="lose"))
    assert r.action == "dont"


def test_strategy_query_recommends_pivot_when_path_dying():
    net = BeliefNetwork()
    aff = AffectRegistry()
    aff.tag("piv", 1.0, 1.0)
    net.affect = aff  # noqa: SLF001
    net._tractability_history = [("piv", True)]  # noqa: SLF001
    net._phase_durations = [1.0]  # noqa: SLF001
    net._eigen_progress = [1.0, 0.05]  # noqa: SLF001
    r = strategy_query(net, Goal(id="piv"))
    assert r.action == "pivot"


def test_strategy_query_recommends_wait_in_middle():
    net = BeliefNetwork()
    aff = AffectRegistry()
    aff.tag("mid", 0.5, 0.5)
    net.affect = aff  # noqa: SLF001
    net._tractability_history = [("mid", True), ("mid", False)]  # noqa: SLF001
    net._phase_durations = [1.0]  # noqa: SLF001
    net._eigen_progress = [1.0, 0.92]  # noqa: SLF001 — low dying
    r = strategy_query(net, Goal(id="mid"))
    assert r.action == "wait"


def test_strategy_query_no_agency_returns_recommendation_only():
    net = BeliefNetwork()
    aff = AffectRegistry()
    aff.tag("n", 0.5, 0.5)
    net.affect = aff  # noqa: SLF001
    pre = len(net.beliefs)
    r = strategy_query(net, Goal(id="n"))
    assert isinstance(r, Recommendation)
    assert len(net.beliefs) == pre
