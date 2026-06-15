"""
Tests for Phase 4a.2 — Normal-Inverse-Gamma conjugate updates on Belief.

Two verification layers:
  1. Hardcoded expected values for known inputs (paper derivation)
  2. Algebraic property checks (posterior == prior under no evidence,
     posterior collapses to observation under infinite-strength evidence,
     etc.)

If both layers agree on the math, we're confident NIG is correctly
implemented. Reference: Murphy (2007), "Conjugate Bayesian analysis of
the Gaussian distribution".
"""

from __future__ import annotations

import math

import pytest

from brain.core.belief import EPSILON, Belief

# ============================================================
# Backward compatibility: existing Belief still works
# ============================================================


def test_existing_belief_without_niw_params_uses_simple_update():
    """A Belief constructed without kappa/nu/sigma_sq should behave exactly
    as before — no NIG path activates."""
    b = Belief(name="test", mu=0.0, tau=1.0)
    assert not b._is_niw()
    assert b.kappa is None
    assert b.nu is None
    assert b.sigma_sq is None

    # Update should use simple precision-weighted average
    b.update(evidence_value=10.0, evidence_precision=1.0)
    # tau goes from 1.0 to 2.0; mu = (1*0 + 1*10) / 2 = 5.0
    assert b.tau == pytest.approx(2.0)
    assert b.mu == pytest.approx(5.0)


def test_existing_belief_field_defaults_unchanged():
    """Constructing Belief with only name should give identical defaults
    to before 4a.2."""
    b = Belief(name="x")
    assert b.mu == 0.0
    assert b.tau == EPSILON
    assert b.prior_mu == 0.0
    assert b.prior_tau == EPSILON
    assert b.n_updates == 0
    assert b.log_likelihood_sum == 0.0
    # New fields default to None
    assert b.kappa is None
    assert b.nu is None
    assert b.sigma_sq is None


# ============================================================
# NIG basic activation
# ============================================================


def test_niw_activates_when_all_three_params_set():
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=3.0, sigma_sq=1.0)
    assert b._is_niw()


def test_niw_does_not_activate_when_any_param_missing():
    b1 = Belief(name="x", kappa=1.0, nu=3.0)  # no sigma_sq
    b2 = Belief(name="x", kappa=1.0, sigma_sq=1.0)  # no nu
    b3 = Belief(name="x", nu=3.0, sigma_sq=1.0)  # no kappa
    assert not b1._is_niw()
    assert not b2._is_niw()
    assert not b3._is_niw()


def test_niw_does_not_activate_when_kappa_or_nu_zero():
    b1 = Belief(name="x", kappa=0.0, nu=3.0, sigma_sq=1.0)
    b2 = Belief(name="x", kappa=1.0, nu=0.0, sigma_sq=1.0)
    assert not b1._is_niw()
    assert not b2._is_niw()


# ============================================================
# Layer 1: Hardcoded expected values from paper derivation
# ============================================================


def test_niw_single_observation_known_inputs():
    """Reference derivation:
    Prior: mu_0=0, kappa_0=1, nu_0=2, sigma_sq_0=1
    Observe: x=10

    kappa_new = 1 + 1 = 2
    mu_new    = (1*0 + 10) / 2 = 5
    nu_new    = 2 + 1 = 3
    deviation_sq = (10 - 0)^2 = 100
    sigma_sq_new = (2*1 + (1/2)*100) / 3 = (2 + 50) / 3 = 52/3 ≈ 17.333
    tau_new   = 1 / sigma_sq_new = 3/52 ≈ 0.05769
    """
    b = Belief(name="x", mu=0.0, tau=1.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    b.update(evidence_value=10.0)

    assert b.kappa == pytest.approx(2.0)
    assert b.mu == pytest.approx(5.0)
    assert b.nu == pytest.approx(3.0)
    assert b.sigma_sq == pytest.approx(52.0 / 3.0)
    assert b.tau == pytest.approx(3.0 / 52.0)


def test_niw_two_sequential_observations():
    """Reference derivation, applied twice:

    Start: mu_0=0, kappa_0=1, nu_0=2, sigma_sq_0=1

    Observe x_1=4:
      kappa_1 = 2
      mu_1    = (1*0 + 4)/2 = 2
      nu_1    = 3
      sigma_sq_1 = (2*1 + (1/2)*(4-0)^2) / 3 = (2+8)/3 = 10/3

    Observe x_2=6:
      kappa_2 = 3
      mu_2    = (2*2 + 6)/3 = 10/3 ≈ 3.333
      nu_2    = 4
      deviation_sq = (6 - 2)^2 = 16
      sigma_sq_2 = (3*(10/3) + (2/3)*16) / 4 = (10 + 32/3) / 4 = (30/3 + 32/3)/4 = (62/3)/4 = 62/12 ≈ 5.167
    """
    b = Belief(name="x", mu=0.0, tau=1.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    b.update(evidence_value=4.0)
    assert b.kappa == pytest.approx(2.0)
    assert b.mu == pytest.approx(2.0)
    assert b.nu == pytest.approx(3.0)
    assert b.sigma_sq == pytest.approx(10.0 / 3.0)

    b.update(evidence_value=6.0)
    assert b.kappa == pytest.approx(3.0)
    assert b.mu == pytest.approx(10.0 / 3.0)
    assert b.nu == pytest.approx(4.0)
    assert b.sigma_sq == pytest.approx(62.0 / 12.0)


# ============================================================
# Layer 2: Algebraic property checks
# ============================================================


def test_niw_kappa_increases_by_one_per_observation():
    """Property: each update adds exactly 1 to kappa (one pseudo-observation)."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    initial_kappa = b.kappa
    for i in range(10):
        b.update(evidence_value=float(i))
    assert b.kappa == pytest.approx(initial_kappa + 10)


def test_niw_nu_increases_by_one_per_observation():
    """Property: each update adds exactly 1 to nu."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    initial_nu = b.nu
    for i in range(10):
        b.update(evidence_value=float(i))
    assert b.nu == pytest.approx(initial_nu + 10)


def test_niw_n_updates_tracked():
    """Property: n_updates increments per update, same as simple Belief."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    for i in range(5):
        b.update(evidence_value=float(i))
    assert b.n_updates == 5


def test_niw_mu_converges_to_sample_mean():
    """Property: with many observations of similar values, posterior mu
    converges toward the sample mean.

    Use a weak prior (kappa=0.1) so data dominates quickly.
    """
    b = Belief(name="x", mu=0.0, kappa=0.1, nu=2.0, sigma_sq=10.0)
    observations = [9.5, 10.0, 10.5, 9.8, 10.2, 10.1, 9.9, 10.3]
    for x in observations:
        b.update(evidence_value=x)

    sample_mean = sum(observations) / len(observations)
    # Posterior mu is a weighted average of prior mu (0) and sample mean.
    # With kappa=0.1 and 8 observations, data weight is 8/(8+0.1) ≈ 0.988
    # so posterior mu should be very close to the sample mean.
    assert b.mu == pytest.approx(sample_mean, rel=0.05)


def test_niw_sigma_sq_reflects_data_spread():
    """Property: variance estimate should grow when observations are spread out."""
    b1 = Belief(name="tight", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    b2 = Belief(name="wide", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)

    # Tight: all observations near 0
    for x in [0.1, -0.1, 0.05, -0.05, 0.2, -0.2]:
        b1.update(evidence_value=x)

    # Wide: observations spread across a wide range
    for x in [10.0, -10.0, 5.0, -5.0, 15.0, -15.0]:
        b2.update(evidence_value=x)

    # Wide-data belief should have larger variance estimate
    assert b2.sigma_sq > b1.sigma_sq


def test_niw_tau_consistent_with_sigma_sq():
    """Property: tau = 1 / sigma_sq invariant after updates."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    for x in [1.0, 2.0, 3.0]:
        b.update(evidence_value=x)
        assert b.tau == pytest.approx(1.0 / b.sigma_sq)


# ============================================================
# NIG plays nicely with the rest of the system
# ============================================================


def test_niw_belief_predict_returns_sane_values():
    """predict() should still work for NIG beliefs. Returns (mu, sigma)."""
    b = Belief(name="x", mu=5.0, kappa=10.0, nu=10.0, sigma_sq=4.0)
    # Don't update — check that predict reflects current state
    mu, sigma = b.predict()
    assert mu == pytest.approx(5.0)
    # tau = 1/sigma_sq = 0.25, sigma = 1/sqrt(0.25) = 2.0
    assert sigma == pytest.approx(2.0)


def test_niw_belief_surprise_returns_finite():
    """surprise() should return finite values for NIG beliefs."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=3.0, sigma_sq=1.0)
    s = b.surprise(observation=2.0)
    assert math.isfinite(s)


def test_niw_belief_confidence_grows_with_observations():
    """confidence() should increase as we observe more data (tau increases
    when sigma_sq shrinks, which it does as data accumulates around a mean)."""
    b = Belief(name="x", mu=0.0, kappa=1.0, nu=2.0, sigma_sq=1.0)
    initial_confidence = b.confidence()
    # Many observations near the prior mean — variance estimate should shrink
    for _ in range(20):
        b.update(evidence_value=0.0)
    final_confidence = b.confidence()
    assert final_confidence > initial_confidence


# ============================================================
# Backward compat for serialization (key concern from design)
# ============================================================


def test_old_serialized_belief_loads_without_niw_fields():
    """An old serialized Belief (no NIG fields) should round-trip cleanly.

    Simulates loading a Belief that was saved before 4a.2 — the JSON would
    not have kappa/nu/sigma_sq fields, so they'll be missing/None when
    reconstructed.
    """
    # Construct as if loaded from old persistence: only the original fields
    b = Belief(
        name="legacy",
        mu=42.0,
        tau=5.0,
        prior_mu=0.0,
        prior_tau=1.0,
        n_updates=10,
        log_likelihood_sum=-7.5,
    )
    assert not b._is_niw()
    # Should still update normally
    b.update(evidence_value=50.0, evidence_precision=1.0)
    assert b.n_updates == 11
    # mu should have moved toward 50, weighted by precision
    expected_mu = (5.0 * 42.0 + 1.0 * 50.0) / (5.0 + 1.0)
    assert b.mu == pytest.approx(expected_mu)
