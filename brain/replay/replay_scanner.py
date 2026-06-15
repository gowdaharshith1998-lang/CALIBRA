"""Heuristics for converting memories and outcomes into replay artifacts."""

from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha1
from typing import Any

from brain.evolution import LearningEvent
from brain.graph_memory import GraphNode
from brain.reality.freshness import is_expired
from brain.skills import Skill

from .replay_event import ReplayEvent
from .training_candidate import TrainingCandidate

_ERROR_MARKERS = ("failed", "error", "exception", "traceback")
_SUCCESS_MARKERS = ("fixed", "passed", "resolved")


def _event_id(source: str, category: str, idx: int) -> str:
    return f"replay-{category}-{source}-{idx}"


def _extract_training_candidate(
    event: LearningEvent, candidate_type: str = "belief_extraction"
) -> TrainingCandidate:
    summary_text = (event.summary or "").strip()
    return TrainingCandidate(
        id=f"tc-{sha1((event.id + summary_text).encode('utf-8')).hexdigest()[:14]}",
        input_text=event.input_text or summary_text,
        target_text=event.output_text or summary_text,
        candidate_type=candidate_type,
        confidence=float(event.metadata.get("confidence", 0.75)),
        source_event_ids=(event.id,),
        source_node_ids=event.node_ids,
        metadata={"event_type": event.event_type, "created_at": event.created_at.isoformat()},
    )


def _text_payload(*parts: Any) -> str:
    return " ".join((str(part or "")).lower() for part in parts).strip()


class ReplayScanner:
    def scan_learning_events(self, events: list[LearningEvent]) -> list[ReplayEvent]:
        scanned: list[ReplayEvent] = []
        for i, event in enumerate(events):
            text = _text_payload(event.summary, event.output_text, event.input_text)
            if any(marker in text for marker in _ERROR_MARKERS):
                scanned.append(
                    ReplayEvent(
                        id=_event_id(event.id, "immune", i),
                        replay_type="immune_repair",
                        source_ids=(event.id,),
                        summary=f"immune_repair required from learning event {event.id}",
                        metadata={"event_type": event.event_type},
                    )
                )
                continue

            if any(marker in text for marker in _SUCCESS_MARKERS):
                scanned.append(
                    ReplayEvent(
                        id=_event_id(event.id, "skill", i),
                        replay_type="skill_candidate",
                        source_ids=(event.id,),
                        summary=f"reusable pattern detected in event {event.id}",
                        metadata={"event_type": event.event_type},
                    )
                )

            confidence = float(event.metadata.get("confidence", 0.70))
            if confidence >= 0.90 and "passed" in text and "fixed" in text:
                candidate = _extract_training_candidate(event, candidate_type="belief_extraction")
                scanned.append(
                    ReplayEvent(
                        id=_event_id(event.id, "training", i),
                        replay_type="training_candidate",
                        source_ids=(event.id,),
                        summary=f"high-confidence training candidate from event {event.id}",
                        metadata={"candidate": candidate},
                    )
                )

        return scanned

    def scan_graph_nodes(self, nodes: list[GraphNode]) -> list[ReplayEvent]:
        scanned: list[ReplayEvent] = []
        now = datetime.now(UTC)
        for i, node in enumerate(nodes):
            reasons: list[str] = []
            if node.trust < 0.45:
                reasons.append("low trust")
            if node.freshness is not None and is_expired(node.updated_at, node.freshness, now=now):
                reasons.append("stale")
            if reasons:
                scanned.append(
                    ReplayEvent(
                        id=_event_id(node.id, "memory", i),
                        replay_type="memory_review",
                        source_ids=(node.id,),
                        summary=f"memory review needed ({'; '.join(reasons)})",
                        metadata={"reasons": tuple(reasons)},
                    )
                )
        return scanned

    def scan_skills(self, skills: list[Skill]) -> list[ReplayEvent]:
        scanned: list[ReplayEvent] = []
        for i, skill in enumerate(skills):
            if skill.stage == "deprecated" or skill.failure_count >= 3:
                scanned.append(
                    ReplayEvent(
                        id=_event_id(skill.id, "immune", i),
                        replay_type="immune_repair",
                        source_ids=(skill.id,),
                        summary=f"deprecated or failed skill {skill.id}",
                    )
                )
                continue

            if (
                (
                    skill.stage == "candidate"
                    and skill.success_count >= 1
                    and skill.reliability >= 0.55
                )
                or (
                    skill.stage == "verified"
                    and skill.success_count >= 3
                    and skill.reliability >= 0.75
                )
                or (
                    skill.stage == "precise"
                    and skill.success_count >= 5
                    and skill.reliability >= 0.88
                )
            ):
                scanned.append(
                    ReplayEvent(
                        id=_event_id(skill.id, "skill", i),
                        replay_type="skill_candidate",
                        source_ids=(skill.id,),
                        summary=f"skill promotion opportunity for {skill.id}",
                        metadata={"stage": skill.stage, "reliability": skill.reliability},
                    )
                )

        return scanned
