"""
Phase 5.24 — Interference reasoning orchestrator (Layer 3.3).

Turns a contended OpenCategoricalBelief (top-2 close) into parallel hypotheses
with phase-encoded amplitudes, then uses interference mode to modulate the
expected information gain (EIG) and a curiosity question.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

from brain.core.open_categorical import OpenCategoricalBelief
from brain.curiosity.eig import categorical_entropy_probs
from brain.curiosity.question_generator import template_question
from brain.quantum.phase_belief.belief import PhaseEncodedBelief
from brain.quantum.phase_belief.interference import InterferenceMode, classify_interference
from brain.quantum.phase_belief.phase_derivation import derive_phase


@dataclass(frozen=True, slots=True)
class Hypothesis:
    label: str
    amplitude: complex
    classical_weight: float
    eig: float


@dataclass(frozen=True, slots=True)
class InterferenceReasoningResult:
    belief_id: str
    hypotheses: list[Hypothesis]
    interference_mode: InterferenceMode
    weighted_eig: float
    recommended_question: Optional[str]
    confidence: float


def _normalize_probs_from_counts(counts: dict[str, float]) -> dict[str, float]:
    total = sum(max(1e-12, float(v)) for v in counts.values())
    if total <= 0:
        return {k: 0.0 for k in counts}
    return {k: max(1e-12, float(v)) / total for k, v in counts.items()}


def _entropy(probs: dict[str, float]) -> float:
    # Delegate to shared helper for consistent epsilon behavior.
    return float(categorical_entropy_probs(probs))


def _hypothetical_sharpened_entropy(
    probs: dict[str, float],
    *,
    focal: str,
    other: str,
) -> float:
    """
    Mirrors brain.curiosity.eig.eig_clarify_categorical's "sharpen top-2 gap"
    transformation, but with an explicit focal label (for per-hypothesis EIG).
    """
    if focal not in probs:
        return _entropy(probs)
    shrunk = dict(probs)
    merged = min(1.0, float(shrunk.get(focal, 0.0)) + float(shrunk.get(other, 0.0)))
    shrunk[focal] = merged
    if other in shrunk:
        shrunk[other] = 1e-12
    t2 = sum(max(1e-12, v) for v in shrunk.values())
    shrunk = {k: v / t2 for k, v in shrunk.items()}
    return _entropy(shrunk)


def _eig_for_focal(probs: dict[str, float], focal: str, other: str) -> float:
    h0 = _entropy(probs)
    h1 = _hypothetical_sharpened_entropy(probs, focal=focal, other=other)
    return max(0.0, float(h0 - h1))


def detect_contention(
    belief: OpenCategoricalBelief,
    threshold: float = 0.15,
) -> Optional[list[str]]:
    """
    Return the labels of contending categories if top-2 probabilities are within
    `threshold` of each other. Else return None.

    Threshold of 0.15 means: if the top-2 differ by less than 15 percentage
    points of probability mass, they are contending.
    """
    if not isinstance(belief, OpenCategoricalBelief):
        raise TypeError("belief must be an OpenCategoricalBelief")
    if not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)) or threshold < 0:
        raise ValueError("threshold must be a finite number >= 0")

    probs = belief.probabilities()
    if len(probs) < 2:
        return None
    ranked = sorted(probs.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
    (l1, p1), (l2, p2) = ranked[0], ranked[1]
    if abs(float(p1) - float(p2)) <= float(threshold):
        return [str(l1), str(l2)]
    return None


def interference_reason(
    belief: OpenCategoricalBelief,
    *,
    time_s: float,
    context: str,
    contention_threshold: float = 0.15,
) -> Optional[InterferenceReasoningResult]:
    """
    If the belief is contended, generate parallel hypotheses and use
    interference mode to modulate EIG and return a structured result.
    Otherwise returns None (caller should fall back to standard EIG).
    """
    if not isinstance(context, str):
        raise TypeError("context must be a string")

    contenders = detect_contention(belief, threshold=contention_threshold)
    if not contenders:
        return None

    probs = belief.probabilities()
    counts = {}
    for c in getattr(belief, "canonicals", []) or []:
        try:
            counts[str(c["canonical_text"])] = float(c["count"])
        except Exception:
            continue
    if not counts:
        # Fallback to probabilities dict (already normalized) if canonicals aren't readable.
        probs = {str(k): float(v) for k, v in probs.items()}
    else:
        probs = _normalize_probs_from_counts(counts)

    a_label, b_label = contenders[0], contenders[1]
    a_prob, b_prob = float(probs.get(a_label, 0.0)), float(probs.get(b_label, 0.0))

    # Phase encoding per hypothesis label (deterministic).
    phi_a = derive_phase(time_s, f"{context}|{belief.name}|{a_label}")
    phi_b = derive_phase(time_s, f"{context}|{belief.name}|{b_label}")

    a_amp = PhaseEncodedBelief.from_polar(reliability=max(0.0, a_prob), phase=phi_a).amplitude
    b_amp = PhaseEncodedBelief.from_polar(reliability=max(0.0, b_prob), phase=phi_b).amplitude

    mode, _ = classify_interference(a_amp, b_amp)

    eig_a = _eig_for_focal(probs, a_label, b_label)
    eig_b = _eig_for_focal(probs, b_label, a_label)

    hyps = [
        Hypothesis(label=a_label, amplitude=a_amp, classical_weight=a_prob, eig=eig_a),
        Hypothesis(label=b_label, amplitude=b_amp, classical_weight=b_prob, eig=eig_b),
    ]

    # Interference → EIG modulation.
    if mode == InterferenceMode.constructive:
        eig_factor = 1.10
    elif mode == InterferenceMode.destructive:
        eig_factor = 0.50
    else:
        eig_factor = 1.0

    # Score each hypothesis by (classical weight × per-hypothesis EIG).
    scores = [max(0.0, float(h.classical_weight) * float(h.eig)) for h in hyps]
    total_score = sum(scores)
    top_score = max(scores) if scores else 0.0
    confidence = float(top_score / total_score) if total_score > 0 else 0.0

    weighted_eig = float(sum(scores) * eig_factor)
    best_idx = int(scores.index(top_score)) if scores else 0
    top_label = hyps[best_idx].label if hyps else ""
    question = template_question(belief_id=belief.name, top_category=top_label, eig=weighted_eig) if top_label else None

    return InterferenceReasoningResult(
        belief_id=str(belief.name),
        hypotheses=hyps,
        interference_mode=mode,
        weighted_eig=weighted_eig,
        recommended_question=question,
        confidence=confidence,
    )

