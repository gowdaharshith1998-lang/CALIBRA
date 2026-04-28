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
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork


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
CONFIDENCE_FLOOR = 0.3

# Confidence above this → belief is strong enough to commit to an answer
CONFIDENCE_CEILING = 0.7

# Surprise above this → claim contradicts belief enough to flip to UNKNOWN
# even when confidence is high. (Surprise is -log p(observation | state),
# so values above ~3 mean p < 0.05 — claim is unlikely under our belief.)
HIGH_SURPRISE_THRESHOLD = 3.0

# For Categorical (Dirichlet) beliefs: claimed category posterior below this
# counts as "brain disagrees with the claim". Analog of HIGH_SURPRISE_THRESHOLD
# for Gaussian. Will be tuned on a benchmark in Stage 5.
LOW_PROBABILITY_THRESHOLD = 0.2


# ─────────────────────────────────────────────────────────────────
# Main API
# ─────────────────────────────────────────────────────────────────


def calibrated_query(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    belief_name: str,
    value: Optional[object] = None,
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
    # Resolve the underlying BeliefNetwork (HierarchicalNetwork wraps one)
    if isinstance(network, HierarchicalNetwork):
        net = network.network
    elif isinstance(network, BeliefNetwork):
        net = network
    else:
        raise TypeError(f"Unknown network type: {type(network).__name__}")

    # Branch 1: belief doesn't exist → UNKNOWN
    if belief_name not in net.beliefs:
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=0.0,
            surprise=float("nan"),
            free_energy=0.0,
            reasoning=f"No belief named {belief_name!r} in the network.",
        )

    belief = net.beliefs[belief_name]

    # Stage 3: dispatch to per-type handler.
    if isinstance(belief, CategoricalBelief):
        return _calibrated_query_categorical(belief, belief_name, value)
    if not isinstance(belief, Belief):
        raise TypeError(
            f"Unknown belief type for {belief_name!r}: {type(belief).__name__}"
        )

    # Compute the per-belief signals up front so all branches see them.
    confidence = belief.confidence()
    # Free energy via the Stage 4 textbook function (defer import to avoid cycle)
    from brain.core.inference import belief_free_energy_proper
    free_energy = belief_free_energy_proper(belief)

    # Branch 2: belief exists but has no evidence → UNKNOWN
    if belief.n_updates == 0:
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=float("nan"),
            free_energy=free_energy,
            reasoning=(
                f"Belief {belief_name!r} exists but has no evidence "
                f"(n_updates=0). Brain has not yet learned anything about it."
            ),
        )

    # Branches 3-4: topic query (no value) — confidence alone decides
    if value is None:
        if confidence >= CONFIDENCE_CEILING:
            return CalibrationResult(
                state=KnowledgeState.KNOW,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: belief {belief_name!r} has high confidence "
                    f"({confidence:.3f} >= {CONFIDENCE_CEILING}). "
                    f"Brain has an answer."
                ),
            )
        elif confidence <= CONFIDENCE_FLOOR:
            return CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: belief {belief_name!r} has very low "
                    f"confidence ({confidence:.3f} <= {CONFIDENCE_FLOOR}). "
                    f"Brain should not commit to an answer."
                ),
            )
        else:
            return CalibrationResult(
                state=KnowledgeState.UNCERTAIN,
                confidence=confidence,
                surprise=float("nan"),
                free_energy=free_energy,
                reasoning=(
                    f"Topic query: belief {belief_name!r} has middling "
                    f"confidence ({confidence:.3f}). Brain has an opinion "
                    f"but should hedge."
                ),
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
            return CalibrationResult(
                state=KnowledgeState.KNOW,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Confident (confidence={confidence:.3f}) and claim "
                    f"agrees (surprise={surprise:.3f} <= "
                    f"{HIGH_SURPRISE_THRESHOLD})."
                ),
            )
        else:
            # Confident but claim contradicts → UNKNOWN
            return CalibrationResult(
                state=KnowledgeState.UNKNOWN,
                confidence=confidence,
                surprise=surprise,
                free_energy=free_energy,
                reasoning=(
                    f"Confident (confidence={confidence:.3f}) but claim "
                    f"contradicts (surprise={surprise:.3f} > "
                    f"{HIGH_SURPRISE_THRESHOLD}). Brain disagrees and "
                    f"should not endorse the claim."
                ),
            )
    elif confidence <= CONFIDENCE_FLOOR:
        # Too little evidence — UNKNOWN regardless of surprise
        return CalibrationResult(
            state=KnowledgeState.UNKNOWN,
            confidence=confidence,
            surprise=surprise,
            free_energy=free_energy,
            reasoning=(
                f"Belief {belief_name!r} too weak "
                f"(confidence={confidence:.3f} <= {CONFIDENCE_FLOOR}) "
                f"to commit on claim."
            ),
        )
    else:
        # Middling confidence — UNCERTAIN
        return CalibrationResult(
            state=KnowledgeState.UNCERTAIN,
            confidence=confidence,
            surprise=surprise,
            free_energy=free_energy,
            reasoning=(
                f"Middling confidence ({confidence:.3f}). "
                f"Brain has an opinion (surprise={surprise:.3f}) but "
                f"should hedge."
            ),
        )


def _calibrated_query_categorical(
    belief: "CategoricalBelief",
    belief_name: str,
    value: Optional[object],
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

    confidence = belief.confidence()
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
            ),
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
                ),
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
                ),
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
                ),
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
                ),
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
                ),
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
            ),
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
            ),
        )


def _top_category(belief: "CategoricalBelief") -> tuple:
    """Return (category_name, posterior_probability) of the most-probable category."""
    if not belief.alphas:
        return ("<empty>", 0.0)
    total = sum(belief.alphas.values())
    if total <= 0:
        return ("<empty>", 0.0)
    top_cat = max(belief.alphas, key=belief.alphas.get)
    return (top_cat, belief.alphas[top_cat] / total)


def _category_posterior(belief: "CategoricalBelief", category: str) -> float:
    """Return P(category | belief) under the current Dirichlet."""
    if not belief.alphas:
        return 0.0
    if category not in belief.alphas:
        return 0.0
    total = sum(belief.alphas.values())
    if total <= 0:
        return 0.0
    return belief.alphas[category] / total

