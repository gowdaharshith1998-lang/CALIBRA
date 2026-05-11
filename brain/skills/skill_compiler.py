"""Compile LearningEvents / nodes into reusable skill candidates and skills."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha1
from typing import Iterable

from brain.evolution import LearningEvent
from brain.graph_memory import GraphNode

from .skill import Skill
from .skill_candidate import SkillCandidate, candidate_id_from_text


_KEYWORDS = {
    "fix",
    "fixed",
    "debug",
    "resolved",
    "works",
    "passed",
    "steps",
    "procedure",
    "run",
    "check",
    "install",
    "try",
    "verify",
    "error",
    "traceback",
}

_STOP = {"the", "and", "was", "with", "from", "that", "this", "were", "after", "before", "into", "when", "what"}


def _keywords_in(text: str) -> set[str]:
    words = {w.strip(".,:;()[]{}").lower() for w in text.split()}
    return words & _KEYWORDS


def _text_to_steps(text: str, limit: int = 4) -> tuple[str, ...]:
    parts = [p.strip() for p in text.replace("\n", " ").split(".")]
    return tuple(p for p in parts if p and len(p) >= 8)[:limit]


def _to_triggers(text: str) -> tuple[str, ...]:
    tokens = []
    for token in text.lower().replace("/", " ").replace("_", " ").split():
        token = "".join(ch for ch in token if ch.isalnum())
        if len(token) >= 4 and token not in _STOP:
            tokens.append(token)
    deduped = []
    for token in tokens:
        if token not in deduped:
            deduped.append(token)
    return tuple(deduped[:6])


def _candidate_confidence(text: str, matched: set[str]) -> float:
    if not text.strip():
        return 0.0
    match_count = len(matched)
    base = 0.35
    return min(0.95, base + (match_count * 0.12))


class SkillCompiler:
    def from_learning_events(self, events: list[LearningEvent]) -> list[SkillCandidate]:
        candidates: list[SkillCandidate] = []
        for event in events:
            source = (event.summary or "") + " " + (event.output_text or "")
            matched = _keywords_in(source.lower())
            if not matched:
                continue
            name = (event.summary or "Learned Step").strip().split(".")[0][:60]
            candidate = SkillCandidate(
                id=candidate_id_from_text(event.id + source),
                name=name,
                evidence_text=source.strip(),
                trigger_terms=_to_triggers(source),
                proposed_steps=_text_to_steps(source),
                confidence=_candidate_confidence(source, matched),
                source_event_ids=(event.id,),
                metadata={"event_type": event.event_type},
            )
            candidates.append(candidate)
        return candidates

    def from_graph_nodes(self, nodes: list[GraphNode]) -> list[SkillCandidate]:
        candidates: list[SkillCandidate] = []
        for node in nodes:
            matched = _keywords_in(node.text.lower())
            if not matched:
                continue
            evidence = node.text[:240]
            candidate = SkillCandidate(
                id=candidate_id_from_text(node.id + evidence),
                name=" ".join(evidence.split()[:6]),
                evidence_text=evidence,
                trigger_terms=_to_triggers(evidence),
                proposed_steps=_text_to_steps(node.text),
                confidence=_candidate_confidence(evidence, matched),
                source_node_ids=(node.id,),
                metadata={"node_type": node.node_type},
            )
            candidates.append(candidate)
        return candidates

    def compile_skill(self, candidate: SkillCandidate) -> Skill:
        validators = list(candidate.metadata.get("validators", ()))
        lowered = candidate.evidence_text.lower()
        if "model" in lowered and ("load" in lowered or "loading" in lowered):
            validators.extend(
                (
                    "No traceback appears.",
                    "Model returns text.",
                    "Smoke output includes status: ok or local_generation: ok.",
                )
            )

        return Skill(
            id=candidate.id,
            name=candidate.name[:80] if candidate.name.strip() else "Skill",
            description=candidate.evidence_text,
            triggers=candidate.trigger_terms,
            procedure=candidate.proposed_steps or (candidate.name, candidate.evidence_text),
            validators=tuple(dict.fromkeys(validators)),
            success_count=0,
            failure_count=0,
            source_event_ids=candidate.source_event_ids,
            graph_node_ids=candidate.source_node_ids,
            created_at=datetime.now(timezone.utc),
            updated_at=datetime.now(timezone.utc),
            metadata={
                "candidate_id": candidate.id,
                "compiled": True,
                "base_confidence": candidate.confidence,
                **candidate.metadata,
            },
        )


__all__ = ["SkillCompiler"]
