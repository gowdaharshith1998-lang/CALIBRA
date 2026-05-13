"""Phase 36 trusted memory distillation coverage."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory

from brain.learning import TrustedMemorySelector, TrustedTrainingExample, build_examples
from brain.learning.dataset_export import export_jsonl


def test_trusted_selector_includes_evidence_backed_only():
    graph = InMemoryGraphMemory()
    evidence = GraphNode(
        id="e1",
        node_type="evidence",
        text="ingested source",
        metadata={"source_type": "manual_text"},
    )

    trusted = GraphNode(
        id="b1",
        node_type="belief",
        text="Calibra uses graph memory to ground responses.",
        trust=0.9,
        source_ids=(evidence.id,),
    )
    weak = GraphNode(
        id="b2",
        node_type="belief",
        text="n/a",
        trust=0.2,
        source_ids=(),
    )
    graph.add_node(evidence)
    graph.add_node(trusted)
    graph.add_node(weak)
    graph.add_edge(GraphEdge(id="b1->e1", source_id="b1", target_id="e1", edge_type="derived_from"))

    selector = TrustedMemorySelector()
    assert selector.select(graph) == ("b1",)


def test_example_builder_refuses_weak_memory_and_adds_refusal_example():
    graph = InMemoryGraphMemory()
    evidence = GraphNode(
        id="e1",
        node_type="evidence",
        text="policy reference",
        metadata={"source_type": "manual_text"},
    )
    fact = GraphNode(
        id="b1",
        node_type="belief",
        text="An unknown claim requires refusal until evidence is verified.",
        trust=0.88,
        source_ids=(evidence.id,),
    )
    graph.add_node(evidence)
    graph.add_node(fact)
    graph.add_edge(GraphEdge(id="b1->e1", source_id="b1", target_id="e1", edge_type="derived_from"))

    selector = TrustedMemorySelector()
    examples = build_examples(graph, selector)
    instructions = tuple(item.instruction for item in examples)

    assert "refuse_when_no_evidence" in instructions
    assert all(item.id.startswith("ex-") for item in examples)


def test_jsonl_export_writes_deterministic_records(tmp_path):
    example = TrustedTrainingExample(
        id="ex-abc",
        instruction="answer_from_memory",
        input="Calibra persists beliefs.",
        output="Calibra persists beliefs.",
        facts=("Calibra persists beliefs.",),
        evidence_node_ids=("e1",),
        source_node_ids=("b1",),
        tags=("answer_from_memory",),
        created_at=datetime.now(timezone.utc),
    )
    path = tmp_path / "dataset.jsonl"
    count = export_jsonl((example,), str(path))

    assert count == 1
    rows = path.read_text(encoding="utf-8").strip().splitlines()
    payload = json.loads(rows[0])
    assert payload["id"] == "ex-abc"
    assert payload["instruction"] == "answer_from_memory"
