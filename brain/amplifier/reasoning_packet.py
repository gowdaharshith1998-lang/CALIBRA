"""Structured packet for amplifier operations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReasoningPacket:
    query: str
    facts: tuple[str, ...]
    skills: tuple[str, ...]
    evidence_node_ids: tuple[str, ...]
    belief_node_ids: tuple[str, ...]
    uncertainty: float
    source_count: int
    warnings: tuple[str, ...]
