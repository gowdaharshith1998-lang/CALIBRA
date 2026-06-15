"""High-level Calibra runtime orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from os import environ
from uuid import uuid4

from brain.context import ContextPacket, GraphContextBuilder
from brain.evolution import EvolutionLog, LearningEvent
from brain.graph_memory import InMemoryGraphMemory, QuantumGraphTraversal
from brain.organs import (
    NeuralOrgan,
    OrganHealth,
    SmolLM2Organ,
)


def _build_default_graph() -> InMemoryGraphMemory:
    return InMemoryGraphMemory()


def _build_default_organ() -> NeuralOrgan:
    if environ.get("CALIBRA_USE_LOCAL_MODEL") == "1":
        return SmolLM2Organ()
    return _ContextOnlyOrgan()


def _system_prompt(query: str, packet: ContextPacket) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are Calibra, a local cognitive runtime with graph memory and calibrated uncertainty.\n"
                "Use the Calibra Context Packet below.\n"
                "If evidence is missing or weak, say so.\n"
                "Do not invent facts outside the packet."
            ),
        },
        {"role": "user", "content": f"{packet.to_prompt()}\n\nUser query:\n{query}"},
    ]


class _ContextOnlyOrgan:
    """Non-generative local organ that answers only from the context packet."""

    name = "context-only"
    model_id = "context-only"
    capabilities = {"chat", "generate", "summarize", "route"}

    def healthcheck(self) -> OrganHealth:
        return OrganHealth(
            name=self.name,
            status="ready",
            model_id=self.model_id,
            capabilities=tuple(sorted(self.capabilities)),
            detail="answers only from supplied Calibra context; no external model configured",
        )

    def generate(self, prompt: str, *, max_new_tokens: int = 128) -> str:
        return "No external model is configured. I can only answer from a Calibra context packet."

    def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 128) -> str:
        content = messages[-1].get("content", "") if messages else ""
        facts = self._extract_facts(content)
        if not facts:
            return "I do not have enough graph memory to answer this yet. Add real knowledge first."
        return " ".join(facts[:3])

    @staticmethod
    def _extract_facts(content: str) -> list[str]:
        facts: list[str] = []
        in_facts = False
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if line == "Relevant facts:":
                in_facts = True
                continue
            if in_facts and line in {"Warnings:", "Missing:", "Instructions:"}:
                break
            if in_facts and line.startswith("Rationale:"):
                break
            if not in_facts or not line or line == "- none":
                continue
            if ". " in line and line[0].isdigit():
                fact_text = line.split(". ", 1)[1].rsplit(" (node_id=", 1)[0].strip()
                if fact_text:
                    facts.append(fact_text)
        return facts


@dataclass
class CalibraResponse:
    query: str
    answer: str
    context_packet: ContextPacket
    organ_name: str
    learning_event_id: str | None = None


class CalibraRuntime:
    """Glue runtime for context+organ+learning logging."""

    def __init__(
        self,
        *,
        graph: InMemoryGraphMemory | None = None,
        organ: NeuralOrgan | None = None,
        context_builder: GraphContextBuilder | None = None,
        evolution_log: EvolutionLog | None = None,
    ) -> None:
        self.graph = graph or _build_default_graph()
        self.organ = organ or _build_default_organ()
        self.context_builder = context_builder or GraphContextBuilder(
            self.graph, QuantumGraphTraversal(self.graph)
        )
        self.evolution_log = evolution_log

    def ask(self, query: str, *, max_new_tokens: int = 256) -> CalibraResponse:
        packet = self.context_builder.build(query)
        messages = _system_prompt(query, packet)

        # Default to chat API for richer context formatting.
        answer = self.organ.chat(messages, max_new_tokens=max_new_tokens)

        event_id: str | None = None
        if self.evolution_log is not None:
            event = LearningEvent(
                id=str(uuid4()),
                event_type="query_answered",
                created_at=datetime.now(UTC),
                summary=f"query_answered:{query[:64]}",
                input_text=query,
                output_text=answer,
                node_ids=tuple(fact.node_id for fact in packet.facts),
                metadata={
                    "organ": self.organ.name,
                    "context_rationale": packet.rationale,
                },
            )
            self.evolution_log.append(event)
            event_id = event.id

        return CalibraResponse(
            query=query,
            answer=answer,
            context_packet=packet,
            organ_name=self.organ.name,
            learning_event_id=event_id,
        )


def _run_smoke() -> None:
    print("Calibra Alien Core V0 smoke test")
    print("organ: smollm2")
    print("memory: graph enabled")
    runtime = CalibraRuntime()
    packet = runtime.context_builder.build("smoke")
    print("context: packet generated")
    if environ.get("CALIBRA_USE_LOCAL_MODEL") == "1":
        local_output = runtime.organ.generate("smoke probe", max_new_tokens=8)
        if not isinstance(local_output, str):
            raise RuntimeError("Local model probe did not return text output")
        print("local_generation: ok")
    print("status: ok" if packet is not None else "status: fail")


if __name__ == "__main__":
    _run_smoke()
