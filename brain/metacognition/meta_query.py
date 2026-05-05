from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional, Union

from brain.core.calibration import CalibrationResult, KnowledgeState, calibrated_query
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork
from brain.metacognition.meta_belief import CalibrationState, MetaBelief, MetaPredictionRecord, PredictionOutcome
from brain.metacognition.meta_store import MetaStore

_NETWORK_TYPES = (BeliefNetwork, HierarchicalNetwork)
_METASTORE_ATTR = "metacognition_store"
_DEFAULT_METASTORE = MetaStore(path=".calibra/metacognition.json")


@dataclass(frozen=True, slots=True)
class MetaCalibrationResult:
    target: str
    base_calibration: CalibrationResult
    meta_reliability: float
    meta_confidence: float
    meta_state: CalibrationState
    n_track_records: int
    reasoning: str


def _unwrap_network(network: Any) -> BeliefNetwork:
    if isinstance(network, HierarchicalNetwork):
        return network.network
    if isinstance(network, BeliefNetwork):
        return network
    raise TypeError(f"Unknown network type: {type(network).__name__}")


def _get_metastore(network: Any) -> MetaStore:
    store = getattr(network, _METASTORE_ATTR, None)
    if isinstance(store, MetaStore):
        return store
    return _DEFAULT_METASTORE


def _state_to_str(state: KnowledgeState) -> CalibrationState:
    return state.value  # type: ignore[return-value]


def _predicted_correctness(state: KnowledgeState) -> str:
    # KNOW predicts downstream confirmation; UNKNOWN predicts contradiction;
    # UNCERTAIN predicts either downstream outcome will be decisive.
    if state == KnowledgeState.KNOW:
        return "confirmed"
    if state == KnowledgeState.UNKNOWN:
        return "contradicted"
    return "either"


def _meta_state_from_signals(
    *,
    meta_reliability: float,
    meta_confidence: float,
    threshold_short_track: int,
    n_records: int,
) -> CalibrationState:
    if n_records < threshold_short_track:
        return "UNKNOWN"
    if meta_reliability < 0.34:
        return "UNKNOWN"
    if meta_reliability < 0.67:
        return "UNCERTAIN"
    if meta_confidence < 0.25:
        return "UNKNOWN"
    if meta_confidence < 0.8:
        return "UNCERTAIN"
    return "KNOW"


def meta_query(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    belief_id: str,
    *,
    value: Optional[object] = None,
    meta_unknown_threshold: int = 5,
) -> MetaCalibrationResult:
    base = calibrated_query(network, belief_id, value)
    store = _get_metastore(network)
    meta_belief = store.get(belief_id)

    pending_idxs = [i for i, r in enumerate(meta_belief.track) if r.outcome == "pending"]
    if len(pending_idxs) >= 25:
        meta_belief.track.pop(pending_idxs[0])

    meta_belief.append(
        MetaPredictionRecord(
            timestamp=time.time(),
            state=_state_to_str(base.state),
            confidence=float(base.confidence),
            outcome="pending",
        )
    )
    store.upsert(meta_belief)

    meta_reliability = float(meta_belief.reliability)
    meta_confidence = float(base.confidence) * meta_reliability
    meta_state = _meta_state_from_signals(
        meta_reliability=meta_reliability,
        meta_confidence=meta_confidence,
        threshold_short_track=int(meta_unknown_threshold),
        n_records=len(meta_belief.track),
    )

    reasoning = (
        f"Base calibration: {base.state.value} (confidence={base.confidence:.3f}). "
        f"Meta track: n={len(meta_belief.track)}, resolved={meta_belief.n_resolved}, "
        f"reliability={meta_reliability:.3f}. "
        f"Meta-confidence={meta_confidence:.3f} ⇒ meta_state={meta_state}."
    )

    return MetaCalibrationResult(
        target=belief_id,
        base_calibration=base,
        meta_reliability=meta_reliability,
        meta_confidence=meta_confidence,
        meta_state=meta_state,
        n_track_records=len(meta_belief.track),
        reasoning=reasoning,
    )


def record_outcome(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    belief_id: str,
    outcome: PredictionOutcome,
) -> None:
    if outcome not in ("confirmed", "contradicted", "pending"):
        raise ValueError("outcome must be confirmed|contradicted|pending")
    if outcome == "pending":
        return

    store = _get_metastore(network)
    meta_belief = store.get(belief_id)
    for i in range(len(meta_belief.track) - 1, -1, -1):
        if meta_belief.track[i].outcome == "pending":
            meta_belief.track[i].outcome = outcome  # type: ignore[misc]
            store.upsert(meta_belief)
            return
