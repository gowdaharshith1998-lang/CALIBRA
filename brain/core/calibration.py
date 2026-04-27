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

    Stage 1: not implemented. Stages 2-3 implement Gaussian and
    Categorical handling respectively.
    """
    raise NotImplementedError(
        "calibrated_query() is not implemented yet — "
        "Stage 2 will add Gaussian support, Stage 3 will add Categorical."
    )
