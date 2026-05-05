from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

from brain.core.calibration import CalibrationResult, calibrated_query
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork
from brain.core.open_categorical import OpenCategoricalBelief
from brain.curiosity.interference_reasoner import InterferenceReasoningResult, detect_contention, interference_reason
from brain.metacognition.meta_query import MetaCalibrationResult, meta_query


@dataclass(frozen=True, slots=True)
class ReflectiveResult:
    base: CalibrationResult
    meta: MetaCalibrationResult
    interference: Optional[InterferenceReasoningResult]
    reflective_confidence: float
    reflective_state: str
    reasoning: str


def _reflective_state_from(meta_state: str, reflective_confidence: float) -> str:
    if meta_state == "UNKNOWN":
        return "UNKNOWN"
    if reflective_confidence < 0.25:
        return "UNKNOWN"
    if reflective_confidence < 0.8:
        return "UNCERTAIN"
    return "KNOW"


def reflective_query(
    network: Union[BeliefNetwork, HierarchicalNetwork],
    belief_id: str,
    *,
    time_s: float,
    context: str,
    value: Optional[object] = None,
) -> ReflectiveResult:
    base = calibrated_query(network, belief_id, value)
    meta = meta_query(network, belief_id, value=value)

    interference: Optional[InterferenceReasoningResult] = None
    reflective_confidence = float(meta.meta_confidence)

    # Resolve underlying belief for interference fan-out (OpenCategorical contention).
    if isinstance(network, HierarchicalNetwork):
        belief = network.network.beliefs.get(belief_id)
    else:
        belief = network.beliefs.get(belief_id)

    if isinstance(belief, OpenCategoricalBelief):
        if detect_contention(belief) is None:
            interference = None
        else:
            interference = interference_reason(belief, time_s=time_s, context=context)
        if interference is not None:
            mode = interference.interference_mode.value
            if mode == "constructive":
                reflective_confidence = min(1.0, reflective_confidence * 1.10)
            elif mode == "destructive":
                reflective_confidence = reflective_confidence * 0.50
            elif mode == "orthogonal":
                pass
            else:
                # neither — leave reflective_confidence unchanged
                pass

    reflective_state = _reflective_state_from(meta.meta_state, reflective_confidence)

    reasoning_parts = [
        f"Base: {base.state.value} (confidence={base.confidence:.3f}).",
        f"Meta: state={meta.meta_state}, reliability={meta.meta_reliability:.3f}, meta_confidence={meta.meta_confidence:.3f}.",
    ]
    if interference is None:
        reasoning_parts.append("Interference: none (no OpenCategorical contention).")
    else:
        reasoning_parts.append(
            "Interference: mode="
            f"{interference.interference_mode.value}, weighted_eig={interference.weighted_eig:.3f}, "
            f"confidence={interference.confidence:.3f}."
        )
    reasoning_parts.append(
        f"Reflective: confidence={reflective_confidence:.3f}, state={reflective_state}."
    )

    return ReflectiveResult(
        base=base,
        meta=meta,
        interference=interference,
        reflective_confidence=float(reflective_confidence),
        reflective_state=reflective_state,
        reasoning=" ".join(reasoning_parts),
    )
