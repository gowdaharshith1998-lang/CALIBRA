"""
Interface sketch for Phase 4a — hybrid belief network growth.

THIS FILE IS A DESIGN SKETCH, NOT A WORKING IMPLEMENTATION.

It defines the function signatures, dataclasses, and orchestration shape
of the 5-layer hybrid architecture described in docs/DESIGN_4a.md.

All function bodies are `raise NotImplementedError` or trivial stubs.
The point of this file is to verify that the layer interfaces compose
cleanly BEFORE we write 600 lines of real code.

Review checklist when reading this file:
  [ ] Do the dataclass fields capture everything the layers need?
  [ ] Does each layer have a clean input/output contract?
  [ ] Does the observe() orchestration actually flow correctly?
  [ ] Are the stub interfaces (Layer 1, Layer 4) shaped so Phase 5
      can fill them in without breaking the API?
  [ ] Is the public API (network.observe(...)) what we want?
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union


# ============================================================
# Shared types
# ============================================================

Value = Union[float, str]


class ObservationAction(Enum):
    """What observe() decided to do with an incoming observation."""
    UPDATE_EXISTING = "update_existing"
    SPAWN_RELATED = "spawn_related"
    SPAWN_ISOLATED = "spawn_isolated"


class GovernanceVerdict(Enum):
    """Layer 4 output. In 4a, always ACCEPT. Phase 5 adds the others."""
    ACCEPT = "accept"
    REJECT = "reject"
    DEPRECATE_OLD = "deprecate_old"  # accept new, mark old as deprecated


# ============================================================
# Layer 1 — Extraction (STUB in 4a, real in Phase 5)
# ============================================================

@dataclass
class ObservationCandidate:
    """A single (name_hint, value) pair to be processed.

    In 4a, observe() takes (name_hint, value) directly and wraps them
    in this dataclass. In Phase 5, an upstream extract_candidates(text)
    produces a list of these from natural-language input.
    """
    name_hint: str
    value: Value
    source_text: Optional[str] = None  # filled by Phase 5; None in 4a


def extract_candidates(text: str) -> list[ObservationCandidate]:
    """STUB. Phase 5 implements LLM-based extraction.

    For 4a, observe() does NOT call this — it wraps its arguments directly.
    The function exists here so the API shape is committed.
    """
    raise NotImplementedError("Phase 5: LLM extraction (DIAL-KG dual-track)")


# ============================================================
# Layer 2 — Routing (IMPLEMENTED in 4a, the core new logic)
# ============================================================

@dataclass
class RoutingDecision:
    """Output of Layer 2. Tells Layer 3 what to do."""
    action: ObservationAction
    target_belief_name: Optional[str]   # for UPDATE_EXISTING
    related_to: Optional[str]            # for SPAWN_RELATED
    similarity: float                    # cosine sim to nearest existing
    new_belief_name: Optional[str]       # for SPAWN_*; derived from name_hint


def route(
    candidate: ObservationCandidate,
    network: "HierarchicalNetwork",
    merge_threshold: float = 0.85,
    relation_threshold: float = 0.55,
) -> RoutingDecision:
    """Decide where this observation goes.

    Algorithm (real implementation in 4a.1):
      1. Embed (candidate.name_hint + " " + str(candidate.value))
      2. Find nearest existing belief by cosine similarity
      3. If similarity >= merge_threshold:
           UPDATE_EXISTING(target=nearest)
         elif similarity >= relation_threshold:
           SPAWN_RELATED(related_to=nearest)
         else:
           SPAWN_ISOLATED
    """
    raise NotImplementedError("4a.1: embedding-space routing")


# ============================================================
# Layer 3 — Updating (IMPLEMENTED in 4a)
# ============================================================

@dataclass
class UpdateResult:
    """Output of Layer 3. Tells observe() what actually happened to params."""
    belief_name: str
    was_new: bool
    surprise: float            # surprise of value under final belief
    posterior_summary: dict    # {"mu": ..., "tau": ...} for Gaussian, etc.


def apply_update(
    network: "HierarchicalNetwork",
    decision: RoutingDecision,
    candidate: ObservationCandidate,
) -> UpdateResult:
    """Apply the Bayesian update OR spawn new belief, per RoutingDecision.

    Three sub-paths inferred from candidate.value type and existing belief:
      - Numeric value -> Gaussian belief, NIW conjugate update (4a.2)
      - String value, fixed-categorical existing -> Dirichlet update (existing)
      - String value, no fixed categorical -> open-categorical (4a.2)

    For SPAWN_*, creates a new belief with appropriate type inferred from
    candidate.value, then immediately updates it with that value.
    """
    raise NotImplementedError("4a.1 numeric update; 4a.2 NIW + open-categorical")


# ============================================================
# Layer 4 — Governance (STUB in 4a, real in Phase 5)
# ============================================================

@dataclass
class GovernanceDecision:
    """Output of Layer 4."""
    verdict: GovernanceVerdict
    deprecate_belief: Optional[str] = None  # set if verdict == DEPRECATE_OLD
    reason: Optional[str] = None


def check_contradiction(
    decision: RoutingDecision,
    candidate: ObservationCandidate,
    network: "HierarchicalNetwork",
) -> GovernanceDecision:
    """STUB in 4a — always returns ACCEPT.

    Phase 5: implement DIAL-KG-style governance:
      - Evidence Verification (does source text support this?)
      - Logical Verification (does this contradict existing schemas?)
      - Evolutionary-Intent Verification (state transition vs new fact?)
    """
    return GovernanceDecision(verdict=GovernanceVerdict.ACCEPT)


# ============================================================
# Layer 5 — Retrieval scoring (IMPLEMENTED in 4a, drop-in)
# ============================================================

@dataclass
class ScoredBelief:
    """Output of Layer 5. Replaces raw cosine-similarity ranking."""
    belief_name: str
    relevance: float        # μ — cosine similarity to query
    uncertainty: float      # σ — proxy for retrieval ambiguity
    score: float            # S = μ - λσ
    rank: int


def score_with_uncertainty(
    query_embedding,           # numpy array, type elided in sketch
    candidate_embeddings: dict[str, "np.ndarray"],
    lambda_uncertainty: float = 0.3,
) -> list[ScoredBelief]:
    """Bayesian RAG scoring: S = μ - λσ.

    σ is computed as (1 - similarity_to_second_nearest_neighbor) — a proxy
    for "how confidently is this belief THE right match versus one of many
    plausible matches?"
    """
    raise NotImplementedError("4a.3: Bayesian RAG drop-in")


# ============================================================
# Public API — observe() orchestration
# ============================================================

@dataclass
class ObservationResult:
    """The thing the caller sees when they call network.observe()."""
    belief_name: str
    action: ObservationAction
    related_to: Optional[str]
    surprise: float
    similarity: float
    governance_verdict: GovernanceVerdict


def observe(
    network: "HierarchicalNetwork",
    name_hint: str,
    value: Value,
) -> ObservationResult:
    """Public API entry point — orchestrates Layers 1-5.

    This is what gets attached to HierarchicalNetwork as a method.
    """
    # Layer 1 (stub): wrap args into a candidate
    candidate = ObservationCandidate(name_hint=name_hint, value=value)

    # Layer 2: route
    decision = route(candidate, network)

    # Layer 4 (stub): governance check (always ACCEPT in 4a)
    governance = check_contradiction(decision, candidate, network)
    if governance.verdict == GovernanceVerdict.REJECT:
        # In 4a this branch is unreachable; Phase 5 will use it.
        return ObservationResult(
            belief_name="",
            action=decision.action,
            related_to=None,
            surprise=float("inf"),
            similarity=decision.similarity,
            governance_verdict=governance.verdict,
        )

    # Layer 3: actually update or spawn
    update = apply_update(network, decision, candidate)

    return ObservationResult(
        belief_name=update.belief_name,
        action=decision.action,
        related_to=decision.related_to,
        surprise=update.surprise,
        similarity=decision.similarity,
        governance_verdict=governance.verdict,
    )


# ============================================================
# Required additions to HierarchicalNetwork (for reference)
# ============================================================

# These are signatures HierarchicalNetwork needs to expose for the above
# to work. They go in brain/core/hierarchy.py, not in this file.

class _HierarchicalNetworkAdditions:
    """Signatures only. Real implementations go in hierarchy.py during 4a.1."""

    merge_threshold: float = 0.85
    relation_threshold: float = 0.55
    value_match_threshold: float = 0.80   # for open-categorical
    lambda_uncertainty: float = 0.3       # for Layer 5

    def observe(self, name_hint: str, value: Value) -> ObservationResult:
        """Delegates to module-level observe(self, name_hint, value)."""
        raise NotImplementedError

    def find_nearest_belief(
        self, embedding: "np.ndarray"
    ) -> tuple[Optional[str], float]:
        """Returns (belief_name, cosine_similarity). (None, 0.0) if empty."""
        raise NotImplementedError

    def spawn_belief(
        self, name: str, value: Value, related_to: Optional[str] = None
    ) -> str:
        """Create a new belief, infer type from value, register relations."""
        raise NotImplementedError
