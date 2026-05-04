"""
Phase 4c.1b — _apply_reliability_gate integrated into calibrated_query.

Tests that calibrated_query consults belief.reliability() when there is
a track record (n_confirmed + n_contradicted > 0). Beliefs without a
track record fall back to baseline behavior (effective_reliability=1.0)
so the 376 baseline tests are preserved.

Reliability gating downgrades confident-but-historically-wrong beliefs:
KNOW → UNCERTAIN → UNKNOWN as effective_confidence = raw × reliability
crosses CONFIDENCE_CEILING and CONFIDENCE_FLOOR.
"""

import pytest

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.calibration import (
    KnowledgeState,
    calibrated_query,
    _apply_reliability_gate,
    CONFIDENCE_FLOOR,
    CONFIDENCE_CEILING,
)


# ============================================================
# Fixture helpers
# ============================================================


def _strong_gaussian(name="x", value=10.0, n=50):
    """Build a Belief that hits CONFIDENCE_CEILING."""
    b = Belief(name=name, prior_mu=0.0, prior_tau=1e-9)
    for _ in range(n):
        b.update(evidence_value=value, evidence_precision=1.0)
    return b


def _net_with(belief):
    net = BeliefNetwork()
    net.add_belief(belief)
    return net


def _set_reliability(belief, n_confirmed, n_contradicted):
    """Force a track record so the gate fires."""
    belief.n_confirmed = n_confirmed
    belief.n_contradicted = n_contradicted


# ============================================================
# Group 1: reliability=1.0 (no track record) preserves baseline
# ============================================================


def test_reliability_one_preserves_baseline_know():
    """Fresh belief (no track record) → baseline KNOW preserved."""
    b = _strong_gaussian()
    net = _net_with(b)
    result = calibrated_query(net, "x")
    assert result.state == KnowledgeState.KNOW


def test_reliability_one_preserves_baseline_uncertain():
    """Fresh belief with middling raw confidence → UNCERTAIN preserved."""
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    # A handful of updates → confidence between FLOOR and CEILING
    for _ in range(2):
        b.update(evidence_value=5.0, evidence_precision=1.0)
    net = _net_with(b)
    result = calibrated_query(net, "x")
    assert CONFIDENCE_FLOOR < b.confidence() < CONFIDENCE_CEILING
    assert result.state == KnowledgeState.UNCERTAIN


def test_reliability_one_preserves_baseline_unknown():
    """Fresh belief with no evidence → UNKNOWN preserved."""
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    net = _net_with(b)
    result = calibrated_query(net, "x")
    assert result.state == KnowledgeState.UNKNOWN


# ============================================================
# Group 2: high confidence × low reliability → downgrade
# ============================================================


def test_high_confidence_low_reliability_downgrades_to_uncertain():
    """raw≈0.95, reliability≈0.5 → effective≈0.475 → UNCERTAIN claim."""
    b = _strong_gaussian()
    _set_reliability(b, n_confirmed=1, n_contradicted=1)  # reliability = 2/4 = 0.5
    net = _net_with(b)
    result = calibrated_query(net, "x", value=10.0)
    assert b.confidence() >= CONFIDENCE_CEILING  # raw is high
    assert b.reliability() == pytest.approx(0.5)
    # effective = raw × 0.5 → middling band → UNCERTAIN
    assert result.state == KnowledgeState.UNCERTAIN
    assert CONFIDENCE_FLOOR < result.confidence < CONFIDENCE_CEILING


def test_high_confidence_very_low_reliability_downgrades_to_unknown():
    """raw≈0.95, reliability≈0.1 → effective≈0.095 → UNKNOWN claim."""
    b = _strong_gaussian()
    # reliability = (0+1)/(0+8+2) = 1/10 = 0.1
    _set_reliability(b, n_confirmed=0, n_contradicted=8)
    net = _net_with(b)
    result = calibrated_query(net, "x", value=10.0)
    assert b.reliability() == pytest.approx(0.1)
    assert result.state == KnowledgeState.UNKNOWN
    assert result.confidence <= CONFIDENCE_FLOOR


# ============================================================
# Group 3: topic query gating (value=None)
# ============================================================


def test_topic_query_gating_high_to_uncertain():
    """Topic query: high raw, mid-low reliability → UNCERTAIN."""
    b = _strong_gaussian()
    _set_reliability(b, n_confirmed=1, n_contradicted=1)  # 0.5
    net = _net_with(b)
    result = calibrated_query(net, "x", value=None)
    assert result.state == KnowledgeState.UNCERTAIN


def test_topic_query_gating_high_to_unknown():
    """Topic query: high raw, very low reliability → UNKNOWN."""
    b = _strong_gaussian()
    _set_reliability(b, n_confirmed=0, n_contradicted=8)  # 0.1
    net = _net_with(b)
    result = calibrated_query(net, "x", value=None)
    assert result.state == KnowledgeState.UNKNOWN


# ============================================================
# Group 4: claim query agreement / contradiction
# ============================================================


def test_claim_query_agreement_gated():
    """Confident agreeing claim with low reliability → UNCERTAIN.

    Without the gate this would be KNOW (high conf + low surprise).
    The gate fires before the surprise check controls the outcome.
    """
    b = _strong_gaussian()
    _set_reliability(b, n_confirmed=1, n_contradicted=1)
    net = _net_with(b)
    result = calibrated_query(net, "x", value=10.0)  # value matches mean
    assert result.state == KnowledgeState.UNCERTAIN


def test_claim_query_contradiction_with_low_reliability():
    """Confident contradicting claim with low reliability → still UNKNOWN.

    Reasoning string must mention BOTH the contradiction (surprise)
    AND the gate.
    """
    b = _strong_gaussian()
    _set_reliability(b, n_confirmed=1, n_contradicted=1)
    net = _net_with(b)
    # value far from mean → high surprise contradiction
    result = calibrated_query(net, "x", value=-100.0)
    # With reliability 0.5, effective conf is ~0.475 (middling) — no
    # longer hits the >= CEILING contradiction branch. The gate is
    # what flipped the outcome; reasoning must surface BOTH facts.
    assert result.state == KnowledgeState.UNCERTAIN
    assert "Reliability gate:" in result.reasoning
    # surprise was computed and is part of the reasoning
    assert "surprise" in result.reasoning


# ============================================================
# Group 5: Categorical and OpenCategorical types
# ============================================================


def test_categorical_belief_gated():
    """CategoricalBelief with low reliability is downweighted (topic query)."""
    b = CategoricalBelief(name="lang", alphas={"en": 1.0, "fr": 1.0})
    for _ in range(50):
        b.update("en")
    _set_reliability(b, n_confirmed=1, n_contradicted=1)  # 0.5
    net = _net_with(b)
    result = calibrated_query(net, "lang", value=None)
    # Without gate: raw confidence is high → KNOW. With gate: UNCERTAIN.
    assert result.state == KnowledgeState.UNCERTAIN
    assert "Reliability gate:" in result.reasoning


def test_open_categorical_belief_gated():
    """OpenCategoricalBelief gating verified directly via _apply_reliability_gate.

    OpenCategoricalBelief is not dispatched through calibrated_query
    (Phase 4c.1b out-of-scope; tracked for future Phase 4c.1c). The
    gate helper itself must work on all three belief types.
    """
    b = OpenCategoricalBelief(name="topic")
    for _ in range(20):
        b.update("python programming")
    _set_reliability(b, n_confirmed=1, n_contradicted=1)  # 0.5
    raw = b.confidence()
    effective = _apply_reliability_gate(b, raw)
    assert effective == pytest.approx(raw * 0.5, rel=1e-6)
    assert effective < raw


# ============================================================
# Group 6: reasoning string presence/absence of gate math
# ============================================================


def test_reasoning_string_includes_gate_math_when_active():
    """reliability < 1.0 → reasoning contains 'Reliability gate:' + numbers."""
    b = _strong_gaussian()
    _set_reliability(b, n_confirmed=1, n_contradicted=1)
    net = _net_with(b)
    result = calibrated_query(net, "x", value=10.0)
    assert "Reliability gate:" in result.reasoning
    # f"{x:.3f}" formatting present
    assert "0.500" in result.reasoning  # the reliability value


def test_reasoning_string_omits_gate_math_when_reliability_one():
    """No track record → reasoning omits 'Reliability gate:' suffix."""
    b = _strong_gaussian()
    # Phase 4c.2 auto-detect bumps n_confirmed during the 50 updates;
    # reset to a clean track record so the gate-math omission path
    # (effective reliability 1.0) is exercised.
    _set_reliability(b, n_confirmed=0, n_contradicted=0)
    net = _net_with(b)
    result = calibrated_query(net, "x", value=10.0)
    assert "Reliability gate:" not in result.reasoning


# ============================================================
# Group 7: defensive path for beliefs lacking reliability()
# ============================================================


def test_belief_without_reliability_method_uses_one():
    """Subclass that masks reliability() → calibrated_query treats as 1.0, no exception."""

    class BeliefSansReliability(Belief):
        @property
        def reliability(self):
            raise AttributeError("reliability not available")

    b = BeliefSansReliability(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(50):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net = _net_with(b)
    # Must not raise; must behave as baseline (effective_reliability=1.0).
    result = calibrated_query(net, "x", value=10.0)
    assert result.state == KnowledgeState.KNOW
    assert "Reliability gate:" not in result.reasoning
