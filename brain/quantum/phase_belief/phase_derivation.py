"""
Deterministic phase derivation heuristics.

We derive a phase \\(\\phi \\in [-\\pi, \\pi]\\) from (time, context) in a stable,
reproducible way for tests and downstream reasoning. This is intentionally a
heuristic mapping, not a physical model.

Citations (plain text):
- Busemeyer & Bruza (2012), Quantum Models of Cognition and Decision.
- Pothos & Busemeyer (2022), Quantum cognition: a review and prospects.
- Aerts (quantum-like Bayesian/cognition work on contextuality and concept combinations).
"""

from __future__ import annotations

import hashlib
import math


def wrap_phase(phi: float) -> float:
    """Wrap any real phase to [-pi, pi]."""
    two_pi = 2.0 * math.pi
    phi = math.fmod(phi + math.pi, two_pi)
    if phi < 0:
        phi += two_pi
    return phi - math.pi


def _uint64_from_digest(d: bytes) -> int:
    # First 8 bytes as big-endian unsigned integer.
    return int.from_bytes(d[:8], byteorder="big", signed=False)


def derive_phase(time_s: float | int, context: str, *, salt: str = "calibra.phase_belief") -> float:
    """
    Derive a deterministic phase from time and context.

    - Deterministic across Python processes (does not use `hash()`).
    - Output is wrapped to [-pi, pi].
    """

    if not isinstance(context, str):
        raise TypeError("context must be a string")
    if not isinstance(time_s, (int, float)):
        raise TypeError("time_s must be a number")
    if not math.isfinite(float(time_s)):
        raise ValueError("time_s must be finite")

    msg = f"{salt}|{float(time_s):.9f}|{context}".encode("utf-8")
    digest = hashlib.sha256(msg).digest()
    u = _uint64_from_digest(digest)  # 0..2^64-1
    x01 = u / float(2**64 - 1)  # [0, 1]
    phi = (2.0 * math.pi * x01) - math.pi
    return wrap_phase(phi)

