"""Build deterministic examples from trusted graph nodes."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from brain.graph_memory import InMemoryGraphMemory

from .trusted_memory_selector import TrustedTrainingExample


def _fact_types(node) -> tuple[str, ...]:
    base = ("answer_from_memory",)
    output = node.text.strip()
    if getattr(node, "source_ids", ()):
        return base + ("summarize_evidence",)
    if "how" in output.lower():
        return base + ("explain_concept",)
    if "should" in output.lower() or "must" in output.lower():
        return base + ("identify_uncertainty",)
    return base


def build_examples(graph: InMemoryGraphMemory, selector: object) -> tuple[TrustedTrainingExample, ...]:
    selected = selector.select(graph) if hasattr(selector, "select") else ()

    examples: list[TrustedTrainingExample] = []
    for node_id in selected:
        node = graph.get_node(node_id)
        if node is None:
            continue

        evidence_ids = tuple(node.source_ids)
        tags = _fact_types(node)
        examples.append(
            TrustedTrainingExample(
                id=f"ex-{uuid4().hex[:12]}",
                instruction=tags[0],
                input=node.text,
                output=node.text,
                facts=(node.text,),
                evidence_node_ids=evidence_ids,
                source_node_ids=(node.id,),
                tags=tags,
                created_at=datetime.now(timezone.utc),
            )
        )

        # Build a deterministic refusal-oriented example for weak/uncertain claims.
        if "uncertain" in node.text.lower() or "unknown" in node.text.lower():
            examples.append(
                TrustedTrainingExample(
                    id=f"ex-{uuid4().hex[:12]}",
                    instruction="refuse_when_no_evidence",
                    input=node.text,
                    output="I cannot answer confidently from available evidence.",
                    facts=(node.text,),
                    evidence_node_ids=evidence_ids,
                    source_node_ids=(node.id,),
                    tags=("refuse_when_no_evidence",),
                    created_at=datetime.now(timezone.utc),
                )
            )

        # Build a generic skill-correction example.
        if "skill" in node.text.lower():
            examples.append(
                TrustedTrainingExample(
                    id=f"ex-{uuid4().hex[:12]}",
                    instruction="repair_unsupported_answer",
                    input="repair unsupported answer",
                    output=node.text,
                    facts=(node.text,),
                    evidence_node_ids=evidence_ids,
                    source_node_ids=(node.id,),
                    tags=("repair_unsupported_answer",),
                    created_at=datetime.now(timezone.utc),
                )
            )

    return tuple(examples)
