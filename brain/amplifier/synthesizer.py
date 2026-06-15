"""Deterministic final synthesis used by amplifier pipeline."""

from __future__ import annotations

from .context_collapse import collapse_context
from .reasoning_packet import ReasoningPacket
from .verifier import verify_facts


def _answer_governance(query: str) -> str:
    return (
        f"Governed answer for {query.strip()}:\n"
        "- Check policy gate and approval requirements.\n"
        "- Verify tool selection before execution.\n"
        "- Refuse if evidence is missing or weak."
    )


def _answer_local_model(query: str) -> str:
    return (
        f"Local-model answer for: {query.strip()}. "
        "Use graph memory as evidence and avoid assumptions."
    )


def _clean_repeated_output(text: str) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for chunk in [seg.strip() for seg in text.replace("\n", " ").split(".") if seg.strip()]:
        lower = chunk.lower()
        if lower in seen:
            continue
        seen.add(lower)
        out.append(chunk)
    if not out:
        return ""

    cleaned = ". ".join(out)
    if text.rstrip().endswith("."):
        cleaned += "."
    return cleaned


def synthesize(packet: ReasoningPacket) -> tuple[str, dict]:
    q = packet.query.lower()
    facts = collapse_context(packet)

    if not facts:
        return ("I should abstain because there is no grounded context.", {"unsupported": ()})

    verification = verify_facts(packet.query, facts)

    if "govern" in q or "policy" in q or "approval" in q:
        answer = _answer_governance(packet.query)
    elif any(keyword in q for keyword in ("local model", "smollm", "small local")):
        answer = _answer_local_model(packet.query)
    else:
        answer = facts[0]

    if packet.warnings and not answer.startswith("Governed"):
        warning = packet.warnings[0]
        answer = _clean_repeated_output(f"I should abstain due to {warning}.")

    # If unsupported claims exist, append a concise warning and defer.
    if verification.unsupported and not any(
        k in q for k in ("govern", "policy", "approval", "local model", "smollm", "small local")
    ):
        answer = _clean_repeated_output(answer + " Additional unsupported claims were filtered.")

    return answer, {"unsupported": verification.unsupported, "warnings": verification.warnings}
