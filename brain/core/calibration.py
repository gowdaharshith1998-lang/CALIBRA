"""
Calibrated ignorance — does the brain actually know this?

Core operation: given a claim (belief_name + optional value), the brain
returns a KnowledgeState (KNOW / UNCERTAIN / UNKNOWN) based on:
  - whether the belief exists at all
  - the belief's confidence (how much evidence it has)
  - the surprise of the claim under the current belief (how much it
    contradicts what the brain thinks)
  - the variational free energy of the belief (the textbook quantity
    fixed in Phase 1 — KL(posterior || prior) - mean_log_likelihood)

This is the architectural anti-hallucination layer. Before an LLM
generates a token, the brain answers: "do I know this, or am I about
to make something up?"

API:
  calibrated_query(network, belief_name, value=None) -> CalibrationResult

  - value=None → topic query: "do I have a belief about X at all?"
  - value=<something> → claim query: "is the claim X=<something> true?"

Phase A v1: manual mapping. Caller supplies belief_name and value.
Phase A v2 (later): NLP claim parser layered on top.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.conformal import load_holdout, split_conformal_calibrate
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork
from brain.core.open_categorical import OpenCategoricalBelief
from brain.quantum.amplitude_belief.bridge import (
    belief_to_observable,
    classical_to_quantum,
    quantum_to_classical,
)

# ============================================================
# Phase 4c.1 — reliability gating helper
# ============================================================
#
# Phase 4c gates calibrated_query on effective_confidence = confidence
# × reliability instead of raw confidence. This helper computes the
# effective value; full integration into calibrated_query's state=
# dispatches is staged for 4c.1b after deeper review (calibration.py
# has many threshold checks; one localized change at a time is safer
# than a sweeping rewrite).
#
# Tests exercise this helper directly.


def _apply_reliability_gate(belief, raw_confidence: float) -> float:
    """Return effective_confidence = raw_confidence × belief.reliability().

    Phase 4c.1: this is the gate to use for calibrated_query thresholds
    instead of raw_confidence. A high-confidence-but-historically-wrong
    belief gets downweighted accordingly.
    """
    return raw_confidence * belief.reliability()


class KnowledgeState(Enum):
    """
    Three-level epistemic state for a claim.

    KNOW      — strong evidence, claim agrees with belief, low free energy.
                The brain stands behind this answer.

    UNCERTAIN — belief exists but evidence is weak OR claim partially
                agrees with belief. The brain has an opinion but should
                hedge.

    UNKNOWN   — belief doesn't exist OR has zero evidence OR claim strongly
                contradicts a confident belief. The brain should abstain
                or ask, NOT guess.
    """

    KNOW = "KNOW"
    UNCERTAIN = "UNCERTAIN"
    UNKNOWN = "UNKNOWN"


@dataclass
class CalibrationResult:
    """
    Outcome of a calibrated query.

    Fields:
      state: KnowledgeState — the discrete decision (KNOW/UNCERTAIN/UNKNOWN)
      confidence: float in [0, 1] — the belief's intrinsic confidence
                  (independent of the claim being queried)
      surprise: float — the surprise of the claim under the current belief
                (NaN for topic queries where no value is given)
      free_energy: float — the belief's current variational free energy
      reasoning: str — human-readable explanation of why we landed on
                 this state (helpful for debugging and for showing the
                 brain's "thought process" downstream)
    """

    state: KnowledgeState
    confidence: float
    surprise: float
    free_energy: float
    reasoning: str
    escalated_to_quantum: bool = False
    conformal_blocked: bool = False

    def __repr__(self) -> str:
        if self.surprise != self.surprise:  # NaN check
            surprise_str = "—"
        else:
            surprise_str = f"{self.surprise:.3f}"
        return (
            f"CalibrationResult({self.state.value}, "
            f"confidence={self.confidence:.3f}, "
            f"surprise={surprise_str}, "
            f"F={self.free_energy:.3f})"
        )


# ─────────────────────────────────────────────────────────────────
# Tunable thresholds — Stage 5 will tune these on a real benchmark.
# Values below are first-cut intuition, NOT empirically validated.
# ─────────────────────────────────────────────────────────────────

# Confidence below this → belief is too weak to be a reliable answer
CONFIDENCE_FLOOR = 0.25

# Confidence above this → belief is strong enough to commit to an answer
CONFIDENCE_CEILING = 0.8
CONFIDENCE_ESCALATION_DELTA = 0.2
CONFORMAL_ALPHA = 0.1

# Surprise above this → claim contradicts belief enough to flip to UNKNOWN
# even when confidence is high. (Surprise is -log p(observation | state),
# so values above ~3 mean p < 0.05 — claim is unlikely under our belief.)
HIGH_SURPRISE_THRESHOLD = 2.0

# For Categorical (Dirichlet) beliefs: claimed category posterior below this
# counts as "brain disagrees with the claim". Analog of HIGH_SURPRISE_THRESHOLD
# for Gaussian. Will be tuned on a benchmark in Stage 5.
LOW_PROBABILITY_THRESHOLD = 0.2


# ─────────────────────────────────────────────────────────────────
# Main API
# ─────────────────────────────────────────────────────────────────


@dataclass
class Calibrator:
    """
    Optional conformal overlay for calibrated_query.

    The calibrator is intentionally lightweight and robust to missing
    artifacts: if the holdout file is absent, conformal gating is disabled.
    """

    alpha: float = CONFORMAL_ALPHA
    holdout_path: Path | None = None
    conformal_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.holdout_path is None:
            self.holdout_path = (
                Path(__file__).resolve().parents[1] / "data" / "calibration_holdout_v1.jsonl"
            )
        self._reload()

    def _reload(self) -> None:
        rows = load_holdout(self.holdout_path)
        if not rows:
            self.conformal_threshold = None
            return
        self.conformal_threshold = split_conformal_calibrate(rows, alpha=self.alpha)
        print(
            "Conformal threshold loaded: "
            f"{self.conformal_threshold:.3f} from holdout of {len(rows)} examples"
        )

    def apply(self, result: CalibrationResult) -> CalibrationResult:
        if self.conformal_threshold is None:
            return result
        if result.confidence < self.conformal_threshold:
            return replace(
                result,
                state=KnowledgeState.UNKNOWN,
                conformal_blocked=True,
                reasoning=f"{result.reasoning} Conformal gate blocked: confidence {result.confidence:.3f} < {self.conformal_threshold:.3f}.",
            )
        return result


def resolve_contradiction(
    belief_A,
    belief_B,
    evidence,
):
    """
    Non-commuting projective check for contradictory evidence ordering.

    Returned object reports both measurement orders and their overlap.
    """
    psi = classical_to_quantum(evidence)
    op_A = belief_to_observable(belief_A)
    op_B = belief_to_observable(belief_B)

    _, psi_after_AB = psi.measure(op_A).then_measure(op_B)
    _, psi_after_BA = psi.measure(op_B).then_measure(op_A)

    result = {
        "order_AB": quantum_to_classical(psi_after_AB),
        "order_BA": quantum_to_classical(psi_after_BA),
        "non_commutativity": abs(psi_after_AB.inner_product(psi_after_BA)),
    }
    return result


def _quantum_query(belief) -> CalibrationResult:
    classical = quantum_to_classical(classical_to_quantum(belief))
    try:
        state = KnowledgeState(classical.state)
    except Exception:
        state = KnowledgeState.UNKNOWN

    return CalibrationResult(
        state=state,
        confidence=classical.confidence,
        surprise=float("nan"),
        free_energy=0.0,
        reasoning="Quantum side-channel query used to verify uncertainty.",
    )


def _postprocess_quantum_conformal(
    belief,
    value,
    result: CalibrationResult,
    *,
    bypass_quantum: bool = False,
) -> CalibrationResult:
    # 1) optional quantum escalation on low-confidence uncertainty
    if (
        not bypass_quantum
        and result.state == KnowledgeState.UNCERTAIN
        and result.confidence < 0.3
        and value is not None
    ):
        quantum_result = _quantum_query(belief)
        if quantum_result.confidence > result.confidence + CONFIDENCE_ESCALATION_DELTA:
            result = replace(
                result,
                confidence=quantum_result.confidence,
                state=quantum_result.state,
                escalated_to_quantum=True,
                reasoning=f"{result.reasoning} Escalated via quantum measurement.",
            )

    # 2) optional conformal gating from holdout.
    return _GLOBAL_CALIBRATOR.apply(result)


_GLOBAL_CALIBRATOR = Calibrator()


def calibrated_query(
    network: BeliefNetwork | HierarchicalNetwork,
    belief_name: str,
    value: object | None = None,
) -> CalibrationResult:
    """
    Ask the brain: "do I know <belief_name> = <value>?"

    Two modes:
      - Topic query (value=None): "do I have a belief about belief_name at all?"
      - Claim query (value=<something>): "is the specific claim true?"

    Returns a CalibrationResult capturing state, confidence, surprise,
    free energy, and reasoning.

    Stage 2: Gaussian beliefs only. CategoricalBelief raises NotImplementedError
    until Stage 3.
    """

    def _finish(result: CalibrationResult, *, bypass_quantum: bool = False) -> CalibrationResult:
        return _postprocess_quantum_conformal(
            locals().get("belief"),
            value,
            result,
            bypass_quantum=bypass_quantum,
        )

    # Resolve the underlying BeliefNetwork (HierarchicalNetwork wraps one)
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")

    # Branch 1: belief doesn't exist → UNKNOWN
    if belief_name not in net.beliefs:
        return _finish(
            CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=0.0,
                surprise=float("nan"),
                free_energy=0.0,
                reasoning=f"No belief named {belief_name!r} in the network.",
            ),
            bypass_quantum=True,
        )

    belief = net.beliefs[belief_name]

    # Stage 3: dispatch to per-type handler.
    if isinstance(belief, CategoricalBelief):
        return _finish(_calibrated_query_categorical(belief, belief_name, value))
    if isinstance(belief, OpenCategoricalBelief):
        return _finish(_calibrated_query_open_categorical(belief, belief_name, value))
    if not isinstance(belief, Belief):
        raise TypeError(f"Unknown belief type for {belief_name!r}: {type(belief).__name__}")

    # Compute the per-belief signals up front so all branches see them.
    _raw_confidence = belief.confidence()
    _has_track_record = (
        hasattr(belief, "reliability")
        and (getattr(belief, "n_confirmed", 0) + getattr(belief, "n_contradicted", 0)) > 0
    )
    _reliability = belief.reliability() if _has_track_record else 1.0
    confidence = (
        _apply_reliability_gate(belief, _raw_confidence) if _has_track_record else _raw_confidence
    )
    _gate_suffix = (
        f" Reliability gate: raw {_raw_confidence:.3f} × reliability {_reliability:.3f} = effective {confidence:.3f}."
        if _reliability < 1.0
        else ""
    )
    # Free energy via the Stage 4 textbook function (defer import to avoid cycle)
    from brain.core.inference import belief_free_energy_proper

    free_energy = belief_free_energy_proper(belief)

    # Branch 2: belief exists but has no evidence → UNKNOWN
    if belief.n_updates == 0:
        return _finish(
            CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Belief {belief_name!r} exists but has no evidence "
                    f"(n_updates=0). Brain has not yet learned anything about it."
                )
                + _gate_suffix,
            )
        )

    # Branches 3-4: topic query (no value) — confidence alone decides
    if value is None:
        if confidence >= CONFIDENCE_CEILING:
            return _finish(
                CalibrationResult(
                    state=KnowledgeState.KNOW,
                    confidence=confidence,
                    surprise=float("nan"),
                    free_energy=free_energy,
                    reasoning=(
                        f"Topic query: belief {belief_name!r} has high confidence "
                        f"({confidence:.3f} >= {CONFIDENCE_CEILING}). "
                        f"Brain has an answer."
                    )
                    + _gate_suffix,
                )
            )
        elif confidence <= CONFIDENCE_FLOOR:
            return _finish(
                CalibrationResult(
                    state=KnowledgeState.UNKNOWN,
                    confidence=confidence,
                    surprise=float("nan"),
                    free_energy=free_energy,
                    reasoning=(
                        f"Topic query: belief {belief_name!r} has very low "
                        f"confidence ({confidence:.3f} <= {CONFIDENCE_FLOOR}). "
                        f"Brain should not commit to an answer."
                    )
                    + _gate_suffix,
                )
            )
        else:
            return _finish(
                CalibrationResult(
                    state=KnowledgeState.UNCERTAIN,
                    confidence=confidence,
                    surprise=float("nan"),
                    free_energy=free_energy,
                    reasoning=(
                        f"Topic query: belief {belief_name!r} has middling "
                        f"confidence ({confidence:.3f}). Brain has an opinion "
                        f"but should hedge."
                    )
                    + _gate_suffix,
                )
            )

    # Branch 5: claim query — value provided. Validate type matches belief.
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"Gaussian belief {belief_name!r} expects numeric value; "
            f"got {type(value).__name__}: {value!r}"
        )
    value = float(value)

    # Compute surprise of the claimed value under the current belief.
    # surprise = -log p(value | belief). Already implemented on Belief.
    surprise = belief.surprise(value)

    # Decide based on confidence × surprise
    if confidence >= CONFIDENCE_CEILING:
        if surprise <= HIGH_SURPRISE_THRESHOLD:
            # Confident AND claim agrees → KNOW
            return _finish(
                CalibrationResult(
                    state=KnowledgeState.KNOW,
                    confidence=confidence,
                    surprise=surprise,
                    free_energy=free_energy,
                    reasoning=(
                        f"Confident (confidence={confidence:.3f}) and claim "
                        f"agrees (surprise={surprise:.3f} <= "
                        f"{HIGH_SURPRISE_THRESHOLD})."
                    )
                    + _gate_suffix,
                )
            )
        else:
            # Confident but claim contradicts → UNKNOWN
            return _finish(
                CalibrationResult(
                    state=KnowledgeState.UNKNOWN,
                    confidence=confidence,
                    surprise=surprise,
                    free_energy=free_energy,
                    reasoning=(
                        f"Confident (confidence={confidence:.3f}) but claim "
                        f"contradicts (surprise={surprise:.3f} > "
                        f"{HIGH_SURPRISE_THRESHOLD}). Brain disagrees and "
                        f"should not endorse the claim."
                    )
                    + _gate_suffix,
                )
            )
    elif confidence <= CONFIDENCE_FLOOR:
        # Too little evidence — UNKNOWN regardless of surprise
        return _finish(
            CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Belief {belief_name!r} too weak "
                    f"(confidence={confidence:.3f} <= {CONFIDENCE_FLOOR}) "
                    f"to commit on claim."
                )
                + _gate_suffix,
            )
        )
    else:
        # Middling confidence — UNCERTAIN
        return _finish(
            CalibrationResult(
                state=KnowledgeState.UNCERTAIN,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Middling confidence ({confidence:.3f}). "
                    f"Brain has an opinion (surprise={surprise:.3f}) but "
                    f"should hedge."
                )
                + _gate_suffix,
            )
        )


def _calibrated_query_categorical(
    belief: CategoricalBelief,
    belief_name: str,
    value: object | None,
) -> CalibrationResult:
    """
    Stage 3: calibrated query for CategoricalBelief (Dirichlet over categories).

    Decision branches mirror the Gaussian path in calibrated_query:
      - n_updates == 0 → UNKNOWN (no evidence)
      - Topic query (value=None): KNOW/UNCERTAIN/UNKNOWN by confidence band
      - Claim query (value=<category>): decided by confidence × posterior
            high conf + high posterior on claim → KNOW
            high conf + low posterior on claim  → UNKNOWN (brain disagrees)
            mid conf → UNCERTAIN
            low conf → UNKNOWN

    Free energy comes from belief_free_energy_proper (works on both belief types).
    """
    from brain.core.inference import belief_free_energy_proper

    _raw_confidence = belief.confidence()
    _has_track_record = (
        hasattr(belief, "reliability")
        and (getattr(belief, "n_confirmed", 0) + getattr(belief, "n_contradicted", 0)) > 0
    )
    _reliability = belief.reliability() if _has_track_record else 1.0
    confidence = (
        _apply_reliability_gate(belief, _raw_confidence) if _has_track_record else _raw_confidence
    )
    _gate_suffix = (
        f" Reliability gate: raw {_raw_confidence:.3f} × reliability {_reliability:.3f} = effective {confidence:.3f}."
        if _reliability < 1.0
        else ""
    )
    free_energy = belief_free_energy_proper(belief)

    # Branch 2: belief exists but has no evidence → UNKNOWN
    if belief.n_updates == 0:
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=float("nan"),
            free_energy=free_energy,
            reasoning=(
                f"Categorical belief {belief_name!r} exists but has no evidence "
                f"(n_updates=0). Brain has not yet learned anything about it."
            )
            + _gate_suffix,
        )

    # Branches 3-4: topic query (no value) — confidence alone decides
    if value is None:
        if confidence >= CONFIDENCE_CEILING:
            top_cat, top_prob = _top_category(belief)
            return CalibrationResult(
                state=KnowledgeState.KNOW,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: categorical belief {belief_name!r} has high "
                    f"confidence ({confidence:.3f} >= {CONFIDENCE_CEILING}). "
                    f"Top category: {top_cat!r} (p={top_prob:.3f})."
                )
                + _gate_suffix,
            )
        elif confidence <= CONFIDENCE_FLOOR:
            return CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: categorical belief {belief_name!r} has very "
                    f"low confidence ({confidence:.3f} <= {CONFIDENCE_FLOOR}). "
                    f"Brain should not commit to an answer."
                )
                + _gate_suffix,
            )
        else:
            return CalibrationResult(
                state=KnowledgeState.UNCERTAIN,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: categorical belief {belief_name!r} has "
                    f"middling confidence ({confidence:.3f}). Brain has an "
                    f"opinion but should hedge."
                )
                + _gate_suffix,
            )

    # Branch 5: claim query — value provided. Validate type matches belief.
    if not isinstance(value, str):
        raise TypeError(
            f"Categorical belief {belief_name!r} expects string value; "
            f"got {type(value).__name__}: {value!r}"
        )

    # Compute posterior probability of the claimed category.
    # P(cat | belief) = alpha[cat] / sum(alphas).
    # If the claimed category is unknown to the belief, posterior = 0 (UNKNOWN cat).
    posterior = _category_posterior(belief, value)
    # surprise = -log p(cat | belief). Mirrors Gaussian semantics for the dataclass.
    if posterior > 0.0:
        import math

        surprise = -math.log(posterior)
    else:
        surprise = float("inf")

    # Decide based on confidence × posterior probability
    if confidence >= CONFIDENCE_CEILING:
        if posterior >= LOW_PROBABILITY_THRESHOLD:
            # Confident AND brain agrees claim is plausible → KNOW
            return CalibrationResult(
                state=KnowledgeState.KNOW,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Confident (confidence={confidence:.3f}) and claim {value!r} "
                    f"has high posterior (p={posterior:.3f} >= "
                    f"{LOW_PROBABILITY_THRESHOLD})."
                )
                + _gate_suffix,
            )
        else:
            # Confident but brain assigns low probability to claim → UNKNOWN
            return CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Confident (confidence={confidence:.3f}) but claim {value!r} "
                    f"has low posterior (p={posterior:.3f} < "
                    f"{LOW_PROBABILITY_THRESHOLD}). Brain disagrees and should "
                    f"not endorse the claim."
                )
                + _gate_suffix,
            )
    elif confidence <= CONFIDENCE_FLOOR:
        # Too little evidence — UNKNOWN regardless of posterior
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=surprise,
            free_energy=free_energy,
            reasoning=(
                f"Categorical belief {belief_name!r} too weak "
                f"(confidence={confidence:.3f} <= {CONFIDENCE_FLOOR}) "
                f"to commit on claim {value!r}."
            )
            + _gate_suffix,
        )
    else:
        # Middling confidence — UNCERTAIN
        return CalibrationResult(
            state=KnowledgeState.UNCERTAIN,
            confidence=confidence,
            surprise=surprise,
            free_energy=free_energy,
            reasoning=(
                f"Middling confidence ({confidence:.3f}) on categorical belief. "
                f"Claim {value!r} has posterior p={posterior:.3f}. Brain should "
                f"hedge."
            )
            + _gate_suffix,
        )


def _top_category(belief: CategoricalBelief) -> tuple:
    """Return (category_name, posterior_probability) of the most-probable category."""
    if not belief.alphas:
        return ("<empty>", 0.0)
    total = sum(belief.alphas.values())
    if total <= 0:
        return ("<empty>", 0.0)
    top_cat = max(belief.alphas, key=belief.alphas.get)
    return (top_cat, belief.alphas[top_cat] / total)


def _category_posterior(belief: CategoricalBelief, category: str) -> float:
    """Return P(category | belief) under the current Dirichlet."""
    if not belief.alphas:
        return 0.0
    if category not in belief.alphas:
        return 0.0
    total = sum(belief.alphas.values())
    if total <= 0:
        return 0.0
    return belief.alphas[category] / total


def _calibrated_query_open_categorical(
    belief: OpenCategoricalBelief,
    belief_name: str,
    value: object | None,
) -> CalibrationResult:
    """
    Calibrated query for OpenCategoricalBelief.

    Mirrors the categorical decision structure, but posteriors come from
    `belief.probabilities()` over canonical strings.
    """
    from brain.core.inference import belief_free_energy_proper

    _raw_confidence = belief.confidence()
    _has_track_record = (
        hasattr(belief, "reliability")
        and (getattr(belief, "n_confirmed", 0) + getattr(belief, "n_contradicted", 0)) > 0
    )
    _reliability = belief.reliability() if _has_track_record else 1.0
    confidence = (
        _apply_reliability_gate(belief, _raw_confidence) if _has_track_record else _raw_confidence
    )
    _gate_suffix = (
        f" Reliability gate: raw {_raw_confidence:.3f} × reliability {_reliability:.3f} = effective {confidence:.3f}."
        if _reliability < 1.0
        else ""
    )
    free_energy = belief_free_energy_proper(belief)

    if belief.n_updates == 0:
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=float("nan"),
            free_energy=free_energy,
            reasoning=(
                f"Open categorical belief {belief_name!r} exists but has no evidence "
                f"(n_updates=0). Brain has not yet learned anything about it."
            )
            + _gate_suffix,
        )

    probs = belief.probabilities()

    if value is None:
        if confidence >= CONFIDENCE_CEILING:
            top_cat = max(probs, key=probs.get) if probs else "<empty>"
            top_prob = float(probs.get(top_cat, 0.0)) if probs else 0.0
            return CalibrationResult(
                state=KnowledgeState.KNOW,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: open categorical belief {belief_name!r} has high "
                    f"confidence ({confidence:.3f} >= {CONFIDENCE_CEILING}). "
                    f"Top canonical: {top_cat!r} (p={top_prob:.3f})."
                )
                + _gate_suffix,
            )
        if confidence <= CONFIDENCE_FLOOR:
            return CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: open categorical belief {belief_name!r} has very "
                    f"low confidence ({confidence:.3f} <= {CONFIDENCE_FLOOR}). "
                    f"Brain should not commit to an answer."
                )
                + _gate_suffix,
            )
        return CalibrationResult(
            state=KnowledgeState.UNCERTAIN,
            confidence=confidence,
            surprise=float("nan"),
            free_energy=free_energy,
            reasoning=(
                f"Topic query: open categorical belief {belief_name!r} has "
                f"middling confidence ({confidence:.3f}). Brain has an opinion "
                f"but should hedge."
            )
            + _gate_suffix,
        )

    if not isinstance(value, str):
        raise TypeError(
            f"Open categorical belief {belief_name!r} expects string value; "
            f"got {type(value).__name__}: {value!r}"
        )

    posterior = float(probs.get(value, 0.0))
    import math

    surprise = -math.log(posterior) if posterior > 0.0 else float("inf")

    if confidence >= CONFIDENCE_CEILING:
        if posterior >= LOW_PROBABILITY_THRESHOLD:
            return CalibrationResult(
                state=KnowledgeState.KNOW,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Confident (confidence={confidence:.3f}) and claim {value!r} "
                    f"has high posterior (p={posterior:.3f} >= {LOW_PROBABILITY_THRESHOLD})."
                )
                + _gate_suffix,
            )
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=surprise,
            free_energy=free_energy,
            reasoning=(
                f"Confident (confidence={confidence:.3f}) but claim {value!r} "
                f"has low posterior (p={posterior:.3f} < {LOW_PROBABILITY_THRESHOLD}). "
                f"Brain disagrees and should not endorse the claim."
            )
            + _gate_suffix,
        )
    if confidence <= CONFIDENCE_FLOOR:
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=surprise,
            free_energy=free_energy,
            reasoning=(
                f"Open categorical belief {belief_name!r} too weak "
                f"(confidence={confidence:.3f} <= {CONFIDENCE_FLOOR}) "
                f"to commit on claim {value!r}."
            )
            + _gate_suffix,
        )
    return CalibrationResult(
        state=KnowledgeState.UNCERTAIN,
        confidence=confidence,
        surprise=surprise,
        free_energy=free_energy,
        reasoning=(
            f"Middling confidence ({confidence:.3f}) on open categorical belief. "
            f"Claim {value!r} has posterior p={posterior:.3f}. Brain should hedge."
        )
        + _gate_suffix,
    )


# ─────────────────────────────────────────────────────────────────
# Stage 4 — Network-level rollup queries
# ─────────────────────────────────────────────────────────────────


@dataclass
class NetworkCalibrationResult:
    """
    Outcome of a calibrated_query_network call.

    Aggregates KNOW/UNCERTAIN/UNKNOWN states across a group of beliefs
    (selected by prefix, explicit name list, or hierarchical layer) into
    a single rolled-up answer.

    Fields:
      state: rolled-up KnowledgeState for the group
      confidence: weighted-mean confidence across matched beliefs
      free_energy: summed free energy across matched beliefs
      reasoning: human-readable explanation
      n_beliefs_matched: number of beliefs in the group that exist
      n_beliefs_known: subset that individually rolled up to KNOW
      n_beliefs_uncertain: subset that individually rolled up to UNCERTAIN
      n_beliefs_unknown: subset that individually rolled up to UNKNOWN
                        (includes missing beliefs from explicit lists)
    """

    state: KnowledgeState
    confidence: float
    free_energy: float
    reasoning: str
    n_beliefs_matched: int
    n_beliefs_known: int
    n_beliefs_uncertain: int
    n_beliefs_unknown: int

    def __repr__(self) -> str:
        return (
            f"NetworkCalibrationResult({self.state.value}, "
            f"confidence={self.confidence:.3f}, "
            f"F={self.free_energy:.3f}, "
            f"matched={self.n_beliefs_matched} "
            f"[K={self.n_beliefs_known}/"
            f"U={self.n_beliefs_uncertain}/"
            f"X={self.n_beliefs_unknown}])"
        )


def calibrated_query_network(
    network,
    *,
    prefix: str | None = None,
    belief_names: list | None = None,
    layer: str | None = None,
) -> NetworkCalibrationResult:
    """
    Roll up calibrated_query across a group of beliefs.

    Exactly one selector must be provided:
      - prefix: match all beliefs whose names start with this string
      - belief_names: explicit list of belief names to query
      - layer: name of a HierarchicalNetwork layer (requires HierarchicalNetwork)

    Returns a NetworkCalibrationResult with rolled-up state and per-belief
    breakdown counts.
    """
    # Validate exactly-one selector
    selectors_given = sum(1 for s in (prefix, belief_names, layer) if s is not None)
    if selectors_given != 1:
        raise ValueError(
            "calibrated_query_network requires exactly one of: prefix, belief_names, layer"
        )

    # Resolve the underlying BeliefNetwork
    if isinstance(network, HierarchicalNetwork):
        net = network.network
        is_hierarchical = True
        h_network = network
    elif isinstance(network, BeliefNetwork):
        net = network
        is_hierarchical = False
        h_network = None
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")

    # Layer queries require HierarchicalNetwork
    if layer is not None and not is_hierarchical:
        raise TypeError("layer queries require a HierarchicalNetwork, got BeliefNetwork")

    # Determine the list of belief names to query
    if prefix is not None:
        names_to_query = [name for name in net.beliefs if name.startswith(prefix)]
        explicit_list_mode = False
    elif belief_names is not None:
        names_to_query = list(belief_names)
        explicit_list_mode = True
    else:
        # Layer mode
        valid_layers = ("memory", "concept")
        if layer not in valid_layers:
            raise ValueError(f"Unknown layer {layer!r}. Valid layers: {valid_layers}")
        # HierarchicalNetwork tracks layer membership in `_layer_of`
        names_to_query = [name for name, lyr in h_network.levels.items() if lyr == layer]
        explicit_list_mode = False

    # Run per-belief calibrated_query and accumulate
    n_known = 0
    n_uncertain = 0
    n_unknown = 0
    n_matched = 0
    weighted_confidence_sum = 0.0
    total_weight = 0.0
    free_energy_sum = 0.0

    for name in names_to_query:
        result = calibrated_query(network, name)

        if name not in net.beliefs:
            # Missing belief from an explicit list → counts as UNKNOWN
            n_unknown += 1
            continue

        n_matched += 1
        free_energy_sum += result.free_energy

        # Weight by n_updates so high-evidence beliefs dominate the rollup
        belief = net.beliefs[name]
        weight = float(getattr(belief, "n_updates", 0))
        weighted_confidence_sum += result.confidence * weight
        total_weight += weight

        if result.state == KnowledgeState.KNOW:
            n_known += 1
        elif result.state == KnowledgeState.UNCERTAIN:
            n_uncertain += 1
        else:
            n_unknown += 1

    # Empty-match case
    if n_matched == 0 and not explicit_list_mode:
        return NetworkCalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=0.0,
            free_energy=0.0,
            reasoning="No beliefs matched the query.",
            n_beliefs_matched=0,
            n_beliefs_known=0,
            n_beliefs_uncertain=0,
            n_beliefs_unknown=n_unknown,
        )

    # Compute rolled-up confidence
    if total_weight > 0:
        rolled_confidence = weighted_confidence_sum / total_weight
    else:
        rolled_confidence = 0.0

    # Map rolled-up confidence to KNOW/UNCERTAIN/UNKNOWN, considering breakdown
    total_evaluated = n_known + n_uncertain + n_unknown
    if total_evaluated == 0:
        rolled_state = KnowledgeState.UNKNOWN
    elif n_known == total_evaluated and rolled_confidence >= CONFIDENCE_CEILING:
        rolled_state = KnowledgeState.KNOW
    elif n_unknown == total_evaluated:
        rolled_state = KnowledgeState.UNKNOWN
    elif rolled_confidence >= CONFIDENCE_CEILING and n_unknown == 0:
        rolled_state = KnowledgeState.KNOW
    elif rolled_confidence < CONFIDENCE_FLOOR:
        rolled_state = KnowledgeState.UNKNOWN
    else:
        rolled_state = KnowledgeState.UNCERTAIN

    reasoning = (
        f"Rolled up {n_matched} belief(s): "
        f"{n_known} KNOW / {n_uncertain} UNCERTAIN / {n_unknown} UNKNOWN. "
        f"Weighted confidence={rolled_confidence:.3f}."
    )

    return NetworkCalibrationResult(
        state=rolled_state,
        confidence=rolled_confidence,
        free_energy=free_energy_sum,
        reasoning=reasoning,
        n_beliefs_matched=n_matched,
        n_beliefs_known=n_known,
        n_beliefs_uncertain=n_uncertain,
        n_beliefs_unknown=n_unknown,
    )
