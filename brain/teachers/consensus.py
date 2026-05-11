"""Lightweight consensus voting over teacher responses."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .teacher_response import TeacherResponse


@dataclass
class ConsensusResult:
    task_id: str
    agreed: bool
    confidence: float
    selected_response_id: str | None
    disagreement_reasons: tuple[str, ...]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def compute_consensus(responses: list[TeacherResponse]) -> ConsensusResult:
    if not responses:
        return ConsensusResult(
            task_id="",
            agreed=False,
            confidence=0.0,
            selected_response_id=None,
            disagreement_reasons=("no responses",),
        )

    task_id = responses[0].task_id
    if any(response.task_id != task_id for response in responses):
        raise ValueError("all responses must target the same task")

    if len(responses) == 1:
        single = responses[0]
        return ConsensusResult(
            task_id=task_id,
            agreed=True,
            confidence=max(0.05, single.confidence * 0.55),
            selected_response_id=single.id,
            disagreement_reasons=(),
        )

    buckets: dict[str, list[TeacherResponse]] = {}
    for response in responses:
        buckets.setdefault(_normalize(response.output_text), []).append(response)

    majority = sorted(
        buckets.items(),
        key=lambda item: (len(item[1]), sum(resp.confidence for resp in item[1]) / len(item[1])),
        reverse=True,
    )[0]
    matching_text, matching_group = majority
    selected = matching_group[0]
    if len(matching_group) >= 2:
        agreement = True
    else:
        agreement = False

    reason_set: set[str] = set()
    if agreement:
        reasons: tuple[str, ...] = ()
    else:
        normalized = tuple(sorted(set(_normalize(response.output_text) for response in responses)))
        reason_set.update({f"no shared output; unique outputs={normalized}"})
        reasons = tuple(reason_set)

    confidence = sum(resp.confidence for resp in matching_group) / len(matching_group)
    if agreement:
        confidence = min(0.99, confidence + 0.12)
    else:
        confidence = max(0.0, confidence - 0.15)

    return ConsensusResult(
        task_id=task_id,
        agreed=agreement,
        confidence=confidence,
        selected_response_id=selected.id if agreement or not reasons else selected.id,
        disagreement_reasons=tuple(dict.fromkeys(reasons)),
    )
