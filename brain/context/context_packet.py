"""Compact context packet for Calibra runtime prompts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContextFact:
    node_id: str
    text: str
    confidence: float
    trust: float
    freshness: str | None = None
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextPacket:
    query: str
    facts: tuple[ContextFact, ...]
    warnings: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    rationale: str = ""

    def to_prompt(self) -> str:
        lines = [
            "CALIBRA CONTEXT PACKET",
            f"Query: {self.query}",
            "Relevant facts:",
        ]
        if not self.facts:
            lines.append("- none")
        else:
            for i, fact in enumerate(self.facts, start=1):
                lines.append(
                    f"{i}. {fact.text} "
                    f"(node_id={fact.node_id}, confidence={fact.confidence:.2f}, trust={fact.trust:.2f})"
                )

        if self.warnings:
            lines.append("Warnings:")
            lines.extend(f"- {warning}" for warning in self.warnings)

        if self.missing:
            lines.append("Missing:")
            lines.extend(f"- {item}" for item in self.missing)

        if self.rationale:
            lines.append(f"Rationale: {self.rationale}")

        lines.extend(
            [
                "Instructions:",
                "Use this context, disclose uncertainty, do not invent missing facts.",
            ]
        )
        return "\n".join(lines)
