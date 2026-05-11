"""Tests for Phase 26 research ingestion quality and dedup behavior."""

from __future__ import annotations

from brain.graph_memory import InMemoryGraphMemory
from brain.research import fetch_from_text, ingest_research_source
from brain.storage import MemoryPolicy


def _ingest(text: str) -> InMemoryGraphMemory:
    graph = InMemoryGraphMemory()
    source = fetch_from_text("https://example.com/research", text, source_type="web_page")
    result = ingest_research_source(source, graph, policy=MemoryPolicy(storage_mode="local_only"))
    assert result.skipped_reason is None or result.skipped_reason.startswith("no usable claims")
    return graph


def test_example_dotcom_boilerplate_not_stored():
    graph = _ingest("Learn more.")
    assert len(graph.all_nodes()) == 0


def test_useful_factual_claim_is_preserved():
    graph = _ingest("Model inference latency is stable after tuning.")
    assert graph.all_nodes()
    facts = [node.text for node in graph.all_nodes() if node.node_type == "belief"]
    assert facts
    assert any("inference latency" in text.lower() for text in facts)


def test_duplicate_ingest_is_idempotent():
    text = "The pipeline wrote stable results after the smoke run."
    source = fetch_from_text("https://example.com/research", text, source_type="web_page")
    graph = InMemoryGraphMemory()
    result1 = ingest_research_source(source, graph, policy=MemoryPolicy(storage_mode="local_only"))
    first_count = len(graph.all_nodes())
    result2 = ingest_research_source(source, graph, policy=MemoryPolicy(storage_mode="local_only"))
    second_count = len(graph.all_nodes())

    assert first_count == second_count
    assert isinstance(result2.claim_node_ids, tuple)


def test_vague_hype_claim_rejected():
    graph = _ingest("AI will change everything.")
    claim_texts = [node.text for node in graph.all_nodes() if node.node_type == "belief"]
    assert not claim_texts


def test_technical_short_claim_with_keyword_passes():
    graph = _ingest("Model API error fixed.")
    claim_texts = [node.text for node in graph.all_nodes() if node.node_type == "belief"]
    assert any("api" in text.lower() and "error" in text.lower() for text in claim_texts)
