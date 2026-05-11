"""Build memory headers from context packets."""

from __future__ import annotations

import json
from dataclasses import asdict

from brain.context import ContextPacket


def _fact_lines(packet: ContextPacket) -> list[str]:
    lines: list[str] = []
    for fact in packet.facts:
        lines.append(
            f"- {fact.text} "
            f"(confidence={fact.confidence:.2f}, trust={fact.trust:.2f}, source_ids={','.join(fact.source_ids)})"
        )
    return lines


def build_memory_header(packet: ContextPacket, *, style: str = "compact") -> str:
    if style not in {"compact", "detailed", "json"}:
        raise ValueError(f"unsupported style: {style}")

    if style == "json":
        payload = {
            "query": packet.query,
            "facts": [asdict(fact) for fact in packet.facts],
            "warnings": list(packet.warnings),
            "missing": list(packet.missing),
            "rationale": packet.rationale,
        }
        return json.dumps(payload, indent=2)

    facts = _fact_lines(packet)
    lines = ["CALIBRA MEMORY CONTEXT"]
    lines.append(f"Query: {packet.query}")
    lines.append("Facts:")
    lines.extend(facts if facts else ["- none"])
    if packet.warnings:
        lines.append("Warnings:")
        lines.extend(f"- {warning}" for warning in packet.warnings)
    if style == "detailed":
        lines.append(f"Missing: {', '.join(packet.missing) if packet.missing else 'none'}")
        lines.append(f"Rationale: {packet.rationale or 'none'}")
    lines.append("Instruction: Use this memory as context. Do not invent facts.")
    return "\n".join(lines)
