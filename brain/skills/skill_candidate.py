"""Heuristic candidate extraction from events and nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha1


_NORMALIZATION = str


@dataclass
class SkillCandidate:
    id: str
    name: str
    evidence_text: str
    trigger_terms: tuple[str, ...]
    proposed_steps: tuple[str, ...]
    confidence: float
    source_event_ids: tuple[str, ...] = ()
    source_node_ids: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)


def candidate_id_from_text(text: str) -> str:
    normalized = " ".join((text or "").strip().lower().split())
    if not normalized:
        raise ValueError("candidate text must be non-empty")
    return f"cand-{sha1(normalized.encode('utf-8')).hexdigest()[:14]}"


__all__ = ["candidate_id_from_text", "SkillCandidate"]
