r"""
Phase-encoded belief container.

Represents a belief as a complex amplitude \(a = r e^{i\\phi}\), where the
magnitude \(r\\) behaves like reliability/weight and phase \\(\\phi\\) encodes
contextual alignment or contradiction.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like Bayesian/cognition work on contextuality and concept combinations).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


def _wrap_phase(phi: float) -> float:
    two_pi = 2.0 * math.pi
    phi = math.fmod(phi + math.pi, two_pi)
    if phi < 0:
        phi += two_pi
    return phi - math.pi


@dataclass(frozen=True, slots=True)
class PhaseEncodedBelief:
    """
    Immutable phase-encoded belief amplitude with cached polar form.

    Invariants:
    - `amplitude` is a complex number.
    - `magnitude` is `abs(amplitude)` (cached at construction).
    - `phase` is `arg(amplitude)` wrapped to [-pi, pi].
    """

    amplitude: complex
    magnitude: float
    phase: float

    def __post_init__(self) -> None:
        if not isinstance(self.amplitude, complex):
            raise TypeError("amplitude must be complex")
        if not (isinstance(self.magnitude, (int, float)) and isinstance(self.phase, (int, float))):
            raise TypeError("magnitude and phase must be real numbers")
        if not math.isfinite(self.magnitude) or not math.isfinite(self.phase):
            raise ValueError("magnitude and phase must be finite")

        amp_mag = abs(self.amplitude)
        amp_phase = _wrap_phase(math.atan2(self.amplitude.imag, self.amplitude.real))

        if not math.isclose(self.magnitude, amp_mag, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("magnitude must equal abs(amplitude)")
        if not math.isclose(_wrap_phase(self.phase), amp_phase, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("phase must equal arg(amplitude) wrapped to [-pi, pi]")

    @classmethod
    def from_polar(cls, reliability: float, phase: float) -> "PhaseEncodedBelief":
        """
        Create an amplitude from polar parameters.

        `reliability` is interpreted as magnitude (must be >= 0).
        Phase is wrapped to [-pi, pi] for stable comparisons.
        """

        if not isinstance(reliability, (int, float)) or not isinstance(phase, (int, float)):
            raise TypeError("reliability and phase must be real numbers")
        if not math.isfinite(reliability) or not math.isfinite(phase):
            raise ValueError("reliability and phase must be finite")
        if reliability < 0:
            raise ValueError("reliability must be >= 0")

        wphi = _wrap_phase(float(phase))
        amp = complex(reliability * math.cos(wphi), reliability * math.sin(wphi))
        return cls(amplitude=amp, magnitude=abs(amp), phase=wphi)

    @property
    def reliability(self) -> float:
        return self.magnitude

    def as_dict(self) -> dict[str, Any]:
        return {
            "amplitude": {"real": float(self.amplitude.real), "imag": float(self.amplitude.imag)},
            "magnitude": float(self.magnitude),
            "phase": float(self.phase),
        }


wrap_phase = _wrap_phase

