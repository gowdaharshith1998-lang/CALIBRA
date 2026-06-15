"""
Tests for phase-encoded belief and interference math.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like Bayesian/cognition work on contextuality and concept combinations).
"""

from __future__ import annotations

import math

import pytest

from brain.quantum.phase_belief.belief import PhaseEncodedBelief, wrap_phase
from brain.quantum.phase_belief.interference import (
    InterferenceMode,
    classify_interference,
    combine_amplitudes,
)
from brain.quantum.phase_belief.phase_derivation import derive_phase


def test_wrap_phase_bounded_in_minus_pi_pi():
    for x in [-1000.0, -10.0, -math.pi, -0.1, 0.0, 0.1, math.pi, 10.0, 1000.0]:
        w = wrap_phase(x)
        assert -math.pi <= w <= math.pi


def test_phase_encoded_belief_magnitude_matches_reliability():
    b = PhaseEncodedBelief.from_polar(0.7, 0.123)
    assert math.isclose(abs(b.amplitude), 0.7, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(b.reliability, 0.7, rel_tol=0.0, abs_tol=1e-12)


def test_phase_encoded_belief_arg_matches_phase():
    b = PhaseEncodedBelief.from_polar(0.9, -2.2)
    arg = wrap_phase(math.atan2(b.amplitude.imag, b.amplitude.real))
    assert math.isclose(arg, b.phase, rel_tol=0.0, abs_tol=1e-12)


def test_phase_encoded_belief_rejects_incorrect_cached_magnitude():
    amp = complex(0.3, 0.4)  # |amp| = 0.5
    with pytest.raises(ValueError):
        PhaseEncodedBelief(
            amplitude=amp, magnitude=0.51, phase=wrap_phase(math.atan2(amp.imag, amp.real))
        )


def test_phase_encoded_belief_rejects_incorrect_cached_phase():
    amp = complex(0.3, 0.4)
    with pytest.raises(ValueError):
        PhaseEncodedBelief(amplitude=amp, magnitude=abs(amp), phase=0.0)


def test_derive_phase_deterministic_for_same_inputs():
    p1 = derive_phase(123.456, "ctx:alpha")
    p2 = derive_phase(123.456, "ctx:alpha")
    assert math.isclose(p1, p2, rel_tol=0.0, abs_tol=0.0)


def test_derive_phase_changes_with_context():
    p1 = derive_phase(123.456, "ctx:alpha")
    p2 = derive_phase(123.456, "ctx:beta")
    assert p1 != p2


def test_derive_phase_output_is_bounded():
    for t in [0.0, 1.0, 1e6, -42.0, 3.14159]:
        p = derive_phase(t, "ctx:bounded")
        assert -math.pi <= p <= math.pi


def test_constructive_interference_same_phase_adds_amplitudes():
    a = PhaseEncodedBelief.from_polar(0.4, 0.3).amplitude
    b = PhaseEncodedBelief.from_polar(0.6, 0.3).amplitude
    mode, dphi = classify_interference(
        a, b, constructive_width=1e-9, destructive_width=0.2, orthogonal_width=0.2
    )
    assert mode == InterferenceMode.constructive
    assert abs(dphi) <= 1e-9
    res = combine_amplitudes(
        a, b, constructive_width=1e-9, destructive_width=0.2, orthogonal_width=0.2
    )
    assert res.keep_both is False
    assert res.combined_amplitude is not None
    assert math.isclose(abs(res.combined_amplitude), 1.0, rel_tol=1e-12, abs_tol=1e-12)


def test_destructive_interference_pi_out_of_phase_hedges_sum():
    a = PhaseEncodedBelief.from_polar(0.8, 0.1).amplitude
    b = PhaseEncodedBelief.from_polar(0.8, 0.1 + math.pi).amplitude
    mode, _ = classify_interference(
        a, b, constructive_width=0.2, destructive_width=1e-9, orthogonal_width=0.2
    )
    assert mode == InterferenceMode.destructive
    res = combine_amplitudes(a, b, destructive_width=1e-9, destructive_hedge=0.5)
    assert res.mode == InterferenceMode.destructive
    assert res.keep_both is False
    assert res.combined_amplitude is not None
    # Perfect cancellation -> (a+b)=0, hedge preserves 0.
    assert math.isclose(abs(res.combined_amplitude), 0.0, rel_tol=0.0, abs_tol=1e-12)


def test_destructive_interference_unequal_magnitudes_is_dampened():
    a = PhaseEncodedBelief.from_polar(1.0, 0.0).amplitude
    b = PhaseEncodedBelief.from_polar(0.2, math.pi).amplitude
    res_raw = a + b
    res = combine_amplitudes(a, b, destructive_width=1e-9, destructive_hedge=0.5)
    assert res.mode == InterferenceMode.destructive
    assert res.combined_amplitude is not None
    assert abs(res.combined_amplitude) < abs(res_raw) + 1e-12


def test_orthogonal_interference_near_pi_over_two_keeps_both():
    a = PhaseEncodedBelief.from_polar(0.5, 0.0).amplitude
    b = PhaseEncodedBelief.from_polar(0.5, math.pi / 2.0).amplitude
    mode, _ = classify_interference(
        a, b, orthogonal_width=1e-9, constructive_width=0.2, destructive_width=0.2
    )
    assert mode == InterferenceMode.orthogonal
    res = combine_amplitudes(a, b, orthogonal_width=1e-9)
    assert res.mode == InterferenceMode.orthogonal
    assert res.keep_both is True
    assert res.combined_amplitude is None


def test_numeric_stability_small_phase_noise_still_constructive():
    a = PhaseEncodedBelief.from_polar(0.3, 1.234).amplitude
    b = PhaseEncodedBelief.from_polar(0.3, 1.234 + 1e-10).amplitude
    mode, _ = classify_interference(
        a, b, constructive_width=1e-6, destructive_width=0.2, orthogonal_width=0.2
    )
    assert mode == InterferenceMode.constructive
