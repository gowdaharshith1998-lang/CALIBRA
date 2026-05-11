"""Prompt-context injection helpers."""

from __future__ import annotations

from brain.context import ContextPacket

from .memory_header import build_memory_header


def inject_context(user_prompt: str, packet: ContextPacket, *, style: str = "compact") -> str:
    header = build_memory_header(packet, style=style)
    return "\n\n".join(
        [
            "<Calibra context>",
            header,
            "USER REQUEST:",
            user_prompt,
        ]
    )
