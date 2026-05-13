"""Collapse node-rich context into token-safe facts."""

from __future__ import annotations

from .reasoning_packet import ReasoningPacket


def collapse_context(packet: ReasoningPacket, *, limit: int = 8) -> tuple[str, ...]:
    if not packet.facts:
        return ()

    facts = tuple(dict.fromkeys(fact.strip() for fact in packet.facts if fact and fact.strip()))
    return tuple(f for f in facts if f.lower() not in ("none", "none.", "n/a") )[:limit]
