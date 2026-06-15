r"""
Phase interference classification and amplitude combination.

Given two complex amplitudes \(a_1, a_2\) with phases \\(\\phi_1, \\phi_2\\),
interference is classified by the wrapped phase difference \\(\\Delta\\phi\\).

Modes:
- constructive: near-aligned phases (add coherently)
- destructive: near-opposed phases (hedge/dampen the coherent sum)
- orthogonal: near \\(\\pi/2\\) (treat as independent; keep both amplitudes)

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like Bayesian/cognition work on contextuality and concept combinations).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from .phase_derivation import wrap_phase


class InterferenceMode(StrEnum):
    constructive = "constructive"
    destructive = "destructive"
    orthogonal = "orthogonal"
    neither = "neither"


@dataclass(frozen=True, slots=True)
class InterferenceResult:
    mode: InterferenceMode
    delta_phase: float
    combined_amplitude: complex | None
    keep_both: bool


def _phase(z: complex) -> float:
    return wrap_phase(math.atan2(z.imag, z.real))


def _delta_phase(a: complex, b: complex) -> float:
    return wrap_phase(_phase(b) - _phase(a))


def classify_interference(
    a: complex,
    b: complex,
    *,
    constructive_width: float = 0.20,
    destructive_width: float = 0.20,
    orthogonal_width: float = 0.20,
) -> tuple[InterferenceMode, float]:
    """
    Classify interference based on wrapped phase delta.

    Widths are half-width tolerances (radians) around 0, pi, and pi/2.
    """

    if not isinstance(a, complex) or not isinstance(b, complex):
        raise TypeError("a and b must be complex")
    if any(
        w <= 0 or not math.isfinite(w)
        for w in (constructive_width, destructive_width, orthogonal_width)
    ):
        raise ValueError("widths must be finite and > 0")

    d = _delta_phase(a, b)
    ad = abs(d)

    if ad <= constructive_width:
        return (InterferenceMode.constructive, d)

    if abs(ad - math.pi) <= destructive_width:
        return (InterferenceMode.destructive, d)

    if abs(ad - (math.pi / 2.0)) <= orthogonal_width:
        return (InterferenceMode.orthogonal, d)

    return (InterferenceMode.neither, d)


def combine_amplitudes(
    a: complex,
    b: complex,
    *,
    constructive_width: float = 0.20,
    destructive_width: float = 0.20,
    orthogonal_width: float = 0.20,
    destructive_hedge: float = 0.5,
) -> InterferenceResult:
    """
    Combine two amplitudes according to the classified phase relation.

    - constructive / neither: return coherent sum (a + b)
    - destructive: return hedged coherent sum (a + b) * destructive_hedge
    - orthogonal: return keep_both=True and combined_amplitude=None
    """

    if not (
        isinstance(destructive_hedge, (int, float)) and math.isfinite(float(destructive_hedge))
    ):
        raise TypeError("destructive_hedge must be a finite number")
    if destructive_hedge < 0:
        raise ValueError("destructive_hedge must be >= 0")

    mode, dphi = classify_interference(
        a,
        b,
        constructive_width=constructive_width,
        destructive_width=destructive_width,
        orthogonal_width=orthogonal_width,
    )

    if mode == InterferenceMode.orthogonal:
        return InterferenceResult(
            mode=mode, delta_phase=dphi, combined_amplitude=None, keep_both=True
        )

    if mode == InterferenceMode.destructive:
        return InterferenceResult(
            mode=mode,
            delta_phase=dphi,
            combined_amplitude=(a + b) * float(destructive_hedge),
            keep_both=False,
        )

    return InterferenceResult(
        mode=mode, delta_phase=dphi, combined_amplitude=(a + b), keep_both=False
    )
