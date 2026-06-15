"""Tests for ingestion pipeline into graph memory."""

from __future__ import annotations

from brain.context import GraphContextBuilder
from brain.graph_memory import InMemoryGraphMemory
from brain.ingestion import (
    IngestionResult,
    ingest_conversation,
    ingest_terminal_log,
)
from brain.storage import MemoryPolicy


def _messages(*text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": chunk} for chunk in text]


def test_conversation_creates_evidence_and_claim_nodes():
    graph = InMemoryGraphMemory()
    result = ingest_conversation(
        _messages(
            "The model should work after the fix.",
            "This decision was confirmed after tests passed.",
        ),
        graph,
        policy=MemoryPolicy(storage_mode="local_only"),
    )

    assert isinstance(result, IngestionResult)
    assert result.skipped_reason is None
    assert result.evidence_node_id in {node.id for node in graph.all_nodes()}
    assert result.claim_node_ids

    evidence_node = graph.get_node(result.evidence_node_id)
    assert evidence_node is not None
    assert evidence_node.node_type == "evidence"

    for claim_id in result.claim_node_ids:
        node = graph.get_node(claim_id)
        assert node is not None
        assert node.node_type == "belief"
        assert result.document_id in node.source_ids

        derived = [
            edge for edge in graph.outgoing_edges(claim_id) if edge.edge_type == "derived_from"
        ]
        assert any(edge.target_id == result.evidence_node_id for edge in derived)


def test_terminal_log_ingestion_extracts_passed_facts():
    graph = InMemoryGraphMemory()
    result = ingest_terminal_log(
        "pytest -q\n802 passed, 0 failed\n",
        graph,
        policy=MemoryPolicy(storage_mode="local_only"),
    )

    assert result.skipped_reason is None
    assert result.claim_node_ids
    assert any(
        "passed" in graph.get_node(claim_id).text.lower() for claim_id in result.claim_node_ids
    )

    search = graph.find_by_text("passed", limit=5)
    assert search


def test_never_store_policy_skips_ingestion():
    graph = InMemoryGraphMemory()
    result = ingest_terminal_log(
        "Nothing should be stored.",
        graph,
        policy=MemoryPolicy(storage_mode="never_store"),
    )

    assert result.skipped_reason is not None
    assert graph.all_nodes() == []


def test_ingested_graph_works_with_context_builder():
    graph = InMemoryGraphMemory()
    ingest_terminal_log(
        "The service must be reliable and confirmed.",
        graph,
        policy=MemoryPolicy(storage_mode="local_only"),
    )

    builder = GraphContextBuilder(graph)
    packet = builder.build("reliable", limit=10)
    assert packet.facts
    assert any("reliable" in fact.text for fact in packet.facts)
