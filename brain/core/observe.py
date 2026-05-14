"""
observe.py — Phase 4a.1 implementation.

Public API:
    network.observe(hint=str, value=float|str) -> ObservationResult

Implements Layers 2 (routing), 3 (numeric + categorical update), and stubs
for Layers 1 (extraction) and 4 (governance). Layer 5 (Bayesian RAG
retrieval scoring) lives in belief_retrieval.py — added in 4a.3.

See docs/DESIGN_4a.md for full architecture rationale.

CONSTRAINT: This module MUST NOT call any LLM (Phi-4, etc).
All work here is sentence-transformer embeddings + Bayesian math.
LLM extraction and LLM-based governance belong in Phase 5.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Union, TYPE_CHECKING

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
import numpy as np
import time
from typing import Any

try:  # optional dependency; avoid hard requirement in minimal runtimes.
    from scipy.linalg import expm as _scipy_expm
except Exception:  # pragma: no cover - optional import path
    _scipy_expm = None

if TYPE_CHECKING:
    from brain.core.hierarchy import HierarchicalNetwork
from brain.quantum.amplitude_belief.quantum_belief import QuantumBelief
from brain.quantum.amplitude_belief.unitary import is_unitary


# ============================================================
# Public types
# ============================================================

Value = Union[float, int, str]


class ObservationAction(Enum):
    """What observe() decided to do with an incoming observation."""
    UPDATE_EXISTING = "update_existing"
    SPAWN_RELATED = "spawn_related"
    SPAWN_ISOLATED = "spawn_isolated"


class GovernanceVerdict(Enum):
    """Layer 4 output. In 4a, only ACCEPT is reachable. Phase 5 adds others."""
    ACCEPT = "accept"
    REJECT = "reject"
    DEPRECATE_OLD = "deprecate_old"


def observe_belief(
    belief: Belief,
    evidence: Union[float, str],
    dt_since_last: float,
) -> Belief:
    """
    Quantum-aware posterior evolution entry point (Phase 5).

    Keeps existing Bayesian update path intact and additionally applies a
    unitary evolution step if `belief.quantum_state` exists.
    """
    if dt_since_last <= 0:
        return belief

    qstate = getattr(belief, "quantum_state", None)
    if qstate is None:
        return belief

    if not isinstance(qstate, QuantumBelief):
        return belief

    hamiltonian = getattr(belief, "quantum_hamiltonian", None)
    if hamiltonian is None:
        hamiltonian = np.zeros((qstate.n, qstate.n), dtype=np.complex128)
        if qstate.n > 1:
            hamiltonian[0, 1] = 1.0
            hamiltonian[1, 0] = 1.0

    H = np.asarray(hamiltonian, dtype=np.complex128)
    if H.shape != (qstate.n, qstate.n):
        return belief

    if _scipy_expm is not None:
        U = _scipy_expm(-1j * H * float(dt_since_last))
    else:
        # Fallback via eigendecomposition: U = V diag(exp(lambda_i)) V^{-1}.
        # This is numerically less stable than expm but sufficient for small,
        # near-Hermitian matrices in this project.
        eigvals, eigvecs = np.linalg.eig(-1j * H * float(dt_since_last))
        U = eigvecs @ np.diag(np.exp(eigvals)) @ np.linalg.inv(eigvecs)
    assert is_unitary(U)
    belief.quantum_state = QuantumBelief(state_vector=U @ qstate.state_vector, basis_labels=qstate.basis_labels)
    return belief


@dataclass
class ObservationCandidate:
    """A single (hint, value) pair to be processed.

    In 4a, observe() takes (hint, value) directly and wraps them in this.
    In Phase 5, an upstream extract_candidates(text) produces these from
    natural-language input.
    """
    hint: str
    value: Value
    source_text: Optional[str] = None  # populated by Phase 5; None in 4a


@dataclass
class RoutingDecision:
    """Output of Layer 2. Tells Layer 3 what to do."""
    action: ObservationAction
    target_belief_name: Optional[str]    # for UPDATE_EXISTING
    related_to: Optional[str]             # for SPAWN_RELATED
    similarity: float                     # cosine sim to nearest existing
    new_belief_name: Optional[str]        # for SPAWN_*; derived from hint


@dataclass
class GovernanceDecision:
    """Output of Layer 4 (stub in 4a)."""
    verdict: GovernanceVerdict
    deprecate_belief: Optional[str] = None
    reason: Optional[str] = None


@dataclass
class UpdateResult:
    """Output of Layer 3. Tells observe() what actually happened to params."""
    belief_name: str
    was_new: bool
    surprise: float
    posterior_summary: dict = field(default_factory=dict)


@dataclass
class ObservationResult:
    """The thing the caller sees when they call network.observe()."""
    belief_name: str
    action: ObservationAction
    related_to: Optional[str]
    surprise: float
    similarity: float
    governance_verdict: GovernanceVerdict
    was_new: bool


# ============================================================
# Default thresholds (tunable per-call or per-network)
# ============================================================

DEFAULT_MERGE_THRESHOLD = 0.85       # similarity above which we update existing
DEFAULT_RELATION_THRESHOLD = 0.55    # similarity above which we link related
DEFAULT_NEW_BELIEF_PRECISION = 1.0   # precision of the spawning observation
DEFAULT_UPDATE_PRECISION = 1.0       # precision of subsequent observations
DEFAULT_RELATION_EDGE_WEIGHT = 0.5   # edge weight for SPAWN_RELATED links


# ============================================================
# Layer 1 — Extraction (STUB in 4a)
# ============================================================

def extract_candidates(text: str) -> list[ObservationCandidate]:
    """STUB. Phase 5 will implement LLM-based extraction (DIAL-KG dual-track).

    For 4a, observe() does NOT call this. The function exists so the API
    shape is committed for Phase 5.
    """
    raise NotImplementedError(
        "Phase 5: LLM extraction not implemented. "
        "Use network.observe(hint=..., value=...) directly in 4a."
    )


# ============================================================
# Layer 2 — Routing (REAL)
# ============================================================

def route(
    candidate: ObservationCandidate,
    network: "HierarchicalNetwork",
    merge_threshold: float = DEFAULT_MERGE_THRESHOLD,
    relation_threshold: float = DEFAULT_RELATION_THRESHOLD,
) -> RoutingDecision:
    """Decide where this observation goes.

    Algorithm:
      1. Find nearest existing belief by semantic similarity (uses the
         network's BeliefRetriever via find_nearest_belief()).
      2. Three-way decision based on similarity:
          - similarity >= merge_threshold     -> UPDATE_EXISTING
          - similarity >= relation_threshold  -> SPAWN_RELATED
          - otherwise                          -> SPAWN_ISOLATED
    """
    # Compose query from hint + str(value) so semantically similar observations
    # route together. "user_age 30" vs "user_age 31" still embed close;
    # "user_age 30" vs "favorite_color blue" embed far. Value carries signal.
    query = candidate.hint

    nearest_name, similarity = network.find_nearest_belief(query)

    # Empty network: no comparisons possible, always spawn isolated.
    if nearest_name is None:
        return RoutingDecision(
            action=ObservationAction.SPAWN_ISOLATED,
            target_belief_name=None,
            related_to=None,
            similarity=0.0,
            new_belief_name=candidate.hint,
        )

    if similarity >= merge_threshold:
        return RoutingDecision(
            action=ObservationAction.UPDATE_EXISTING,
            target_belief_name=nearest_name,
            related_to=None,
            similarity=similarity,
            new_belief_name=None,
        )
    elif similarity >= relation_threshold:
        return RoutingDecision(
            action=ObservationAction.SPAWN_RELATED,
            target_belief_name=None,
            related_to=nearest_name,
            similarity=similarity,
            new_belief_name=_unique_name(candidate.hint, network),
        )
    else:
        return RoutingDecision(
            action=ObservationAction.SPAWN_ISOLATED,
            target_belief_name=None,
            related_to=None,
            similarity=similarity,
            new_belief_name=_unique_name(candidate.hint, network),
        )


def _unique_name(hint: str, network: "HierarchicalNetwork") -> str:
    """Return `hint` if available, else hint_2, hint_3, ..."""
    if hint not in network.network.beliefs:
        return hint
    n = 2
    while f"{hint}_{n}" in network.network.beliefs:
        n += 1
    return f"{hint}_{n}"


# ============================================================
# Layer 3 — Updating (REAL — minimal version for 4a.1)
# ============================================================

def apply_update(
    network: "HierarchicalNetwork",
    decision: RoutingDecision,
    candidate: ObservationCandidate,
) -> UpdateResult:
    """Update an existing belief OR spawn a new one, per RoutingDecision.

    Type inference for spawned beliefs:
      - candidate.value is numeric -> Belief (Gaussian)
      - candidate.value is string  -> CategoricalBelief

    For UPDATE_EXISTING:
      - Existing Gaussian belief + numeric value  -> Gaussian update
      - Existing Categorical belief + string value -> Dirichlet update
      - Type mismatch -> raise TypeError

    NOTE: 4a.1 uses Calibra's existing simple Bayesian updates. The
    NIW conjugate upgrade lands in 4a.2.
    """
    if decision.action == ObservationAction.UPDATE_EXISTING:
        return _update_existing(network, decision.target_belief_name, candidate)
    else:
        return _spawn_new(network, decision, candidate)


def _update_existing(
    network: "HierarchicalNetwork",
    target_name: str,
    candidate: ObservationCandidate,
) -> UpdateResult:
    """Update an existing belief with the candidate's value."""
    belief = network.network.beliefs[target_name]
    prior_update_time = float(getattr(belief, "last_update", time.time()))
    level = network.levels.get(target_name, "memory")

    if isinstance(belief, Belief):
        if not isinstance(candidate.value, (int, float)) or isinstance(candidate.value, bool):
            raise TypeError(
                f"Belief {target_name!r} is Gaussian, but value "
                f"{candidate.value!r} is not numeric"
            )
        # Use the level-aware update path so concept beliefs propagate
        # sideways and memory beliefs aggregate upward.
        if level == "memory":
            surprises = network.update_memory(
                memory_name=target_name,
                evidence_value=float(candidate.value),
                evidence_weight=DEFAULT_UPDATE_PRECISION,
            )
        else:
            surprises = network.update_concept(
                concept_name=target_name,
                evidence_value=float(candidate.value),
                evidence_weight=DEFAULT_UPDATE_PRECISION,
            )
        dt = max(0.0, time.time() - prior_update_time)
        observe_belief(belief, candidate.value, dt)
        return UpdateResult(
            belief_name=target_name,
            was_new=False,
            surprise=surprises.get(target_name, 0.0),
            posterior_summary={"mu": belief.mu, "tau": belief.tau},
        )

    elif isinstance(belief, (CategoricalBelief, OpenCategoricalBelief)):
        if not isinstance(candidate.value, str):
            raise TypeError(
                f"Belief {target_name!r} is Categorical, but value "
                f"{candidate.value!r} is not a string"
            )
        if level == "memory":
            surprises = network.update_memory(
                memory_name=target_name,
                evidence_value=candidate.value,
                evidence_weight=DEFAULT_UPDATE_PRECISION,
            )
        else:
            surprises = network.update_concept(
                concept_name=target_name,
                evidence_value=candidate.value,
                evidence_weight=DEFAULT_UPDATE_PRECISION,
            )
        dt = max(0.0, time.time() - prior_update_time)
        observe_belief(belief, candidate.value, dt)
        return UpdateResult(
            belief_name=target_name,
            was_new=False,
            surprise=surprises.get(target_name, 0.0),
            posterior_summary={
                "top": belief.predict()[0],
                "confidence": belief.confidence(),
            },
        )

    else:
        raise TypeError(f"Unknown belief type for {target_name!r}: {type(belief)}")


def _spawn_new(
    network: "HierarchicalNetwork",
    decision: RoutingDecision,
    candidate: ObservationCandidate,
) -> UpdateResult:
    """Create a new belief, infer type from value, register optional relation."""
    new_name = decision.new_belief_name
    assert new_name is not None, "SPAWN_* must have new_belief_name set"

    # Type inference: numeric -> Gaussian, string -> Categorical.
    # bool check must come first because bool is a subclass of int in Python.
    if isinstance(candidate.value, bool):
        raise TypeError(
            f"Cannot spawn belief from bool value {candidate.value!r}. "
            f"Use 'true'/'false' strings if you want categorical, "
            f"or 1.0/0.0 for numeric."
        )
    elif isinstance(candidate.value, (int, float)):
        prior_update_time = time.time()
        # Spawn a Gaussian belief seeded with this observation as the prior mean.
        # Moderate precision so a single observation gives some information
        # but doesn't lock the belief in.
        new_belief = Belief(
            name=new_name,
            mu=float(candidate.value),
            tau=DEFAULT_NEW_BELIEF_PRECISION,
            prior_mu=float(candidate.value),
            prior_tau=DEFAULT_NEW_BELIEF_PRECISION,
        )
        network.add_memory(new_belief)
        # n_updates stays 0 at construction. The seeding observation IS this
        # belief's first observation, so we register it explicitly via update().
        # This makes confidence machinery work correctly.
        surprise = new_belief.update(
            evidence_value=float(candidate.value),
            evidence_precision=DEFAULT_NEW_BELIEF_PRECISION,
        )
        dt = max(0.0, time.time() - prior_update_time)
        observe_belief(new_belief, candidate.value, dt)
        posterior = {"mu": new_belief.mu, "tau": new_belief.tau}

    elif isinstance(candidate.value, str):
        prior_update_time = time.time()
        # Spawn an OpenCategoricalBelief — handles open-vocabulary clustering
        # via embedding similarity. Phase 4a.2 (Z) default for spawned beliefs.
        # If the caller wants a fixed-vocabulary CategoricalBelief, they can
        # construct it explicitly and use add_memory() instead of observe().
        new_belief = OpenCategoricalBelief(name=new_name)
        network.add_memory(new_belief)
        surprise = new_belief.update(
            category=candidate.value,
            evidence_weight=DEFAULT_NEW_BELIEF_PRECISION,
        )
        dt = max(0.0, time.time() - prior_update_time)
        observe_belief(new_belief, candidate.value, dt)
        posterior = {
            "top": new_belief.predict()[0],
            "confidence": new_belief.confidence(),
        }

    else:
        raise TypeError(
            f"Cannot infer belief type for value {candidate.value!r} "
            f"(type: {type(candidate.value).__name__}). "
            f"Supported: int, float, str."
        )

    # If SPAWN_RELATED, link the new belief to the related neighbor.
    # connect_concepts() requires both nodes to be 'concept' level, but we
    # spawn as 'memory'. Use the underlying network.connect() directly —
    # it's level-agnostic, just creates a sideways associative edge in the
    # base BeliefNetwork.
    if decision.action == ObservationAction.SPAWN_RELATED and decision.related_to:
        if decision.related_to in network.network.beliefs:
            network.network.connect(
                new_name,
                decision.related_to,
                weight=DEFAULT_RELATION_EDGE_WEIGHT,
            )

    return UpdateResult(
        belief_name=new_name,
        was_new=True,
        surprise=surprise,
        posterior_summary=posterior,
    )


# ============================================================
# Layer 4 — Governance (STUB in 4a)
# ============================================================

def check_contradiction(
    decision: RoutingDecision,
    candidate: ObservationCandidate,
    network: "HierarchicalNetwork",
) -> GovernanceDecision:
    """STUB in 4a — always returns ACCEPT.

    Phase 5 will implement DIAL-KG-style governance:
      - Evidence Verification (does source text support this?)
      - Logical Verification (does this contradict existing schemas?)
      - Evolutionary-Intent Verification (state transition vs new fact?)
    """
    return GovernanceDecision(verdict=GovernanceVerdict.ACCEPT)


# ============================================================
# Public orchestration: observe()
# ============================================================

def observe(
    network: "HierarchicalNetwork",
    *,
    hint: str,
    value: Value,
) -> ObservationResult:
    """Public API: process an incoming observation.

    Keyword-only args (hint, value) — explicit at every call site.

    Flow: Layer 1 (stub wrap) -> Layer 2 (route) -> Layer 4 (governance stub)
    -> Layer 3 (apply update) -> ObservationResult.

    No LLM calls. ~10ms total (dominated by sentence-transformer embedding
    of the candidate query in Layer 2).
    """
    # Layer 1: wrap into candidate (Phase 5 replaces with extract_candidates)
    candidate = ObservationCandidate(hint=hint, value=value)

    # Layer 2: route
    decision = route(candidate, network)

    # Layer 4 (stub): always ACCEPT in 4a
    governance = check_contradiction(decision, candidate, network)
    if governance.verdict == GovernanceVerdict.REJECT:
        # Unreachable in 4a; preserved for Phase 5 API stability.
        return ObservationResult(
            belief_name="",
            action=decision.action,
            related_to=decision.related_to,
            surprise=float("inf"),
            similarity=decision.similarity,
            governance_verdict=governance.verdict,
            was_new=False,
        )

    # Layer 3: apply
    update = apply_update(network, decision, candidate)

    return ObservationResult(
        belief_name=update.belief_name,
        action=decision.action,
        related_to=decision.related_to,
        surprise=update.surprise,
        similarity=decision.similarity,
        governance_verdict=governance.verdict,
        was_new=update.was_new,
    )
