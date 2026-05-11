"""Tests for read-only research ingestion."""

from __future__ import annotations

from brain.context import GraphContextBuilder
from brain.graph_memory import InMemoryGraphMemory
from brain.research import (
    ResearchIngestionResult,
    fetch_from_text,
    ingest_github_readme_text,
    ingest_paper_text,
    ingest_url_text,
    ingest_research_source,
)
from brain.research import research_source_to_document
from brain.storage import MemoryPolicy
from brain.research.research_source import ResearchSource
from brain.research import source_fetcher

import pytest


def test_manual_research_source_creates_evidence_and_claim_nodes():
    graph = InMemoryGraphMemory()
    source = fetch_from_text(
        "manual:note",
        "Model loading worked after patch. The bug was fixed. Tests passed.",
        source_type="manual_text",
        title="Run Notes",
    )
    result = ingest_research_source(source, graph, policy=MemoryPolicy(storage_mode="local_only"))

    assert isinstance(result, ResearchIngestionResult)
    assert result.skipped_reason is None
    assert result.document_id
    assert result.evidence_node_id in {node.id for node in graph.all_nodes()}
    assert result.claim_node_ids


def test_paper_ingestion_with_abstract_creates_claims():
    graph = InMemoryGraphMemory()
    result = ingest_paper_text(
        "Attention is All You Need",
        "Abstract: We propose a transformer model.",
        "The model runs by attending to all tokens at once.",
        graph,
        policy=MemoryPolicy(storage_mode="local_only"),
    )

    assert result.skipped_reason is None
    assert result.claim_node_ids


def test_github_readme_ingestion_creates_useful_claims():
    graph = InMemoryGraphMemory()
    result = ingest_github_readme_text(
        "https://github.com/example/repo",
        "Run make test before release. The workflow passed and smoke check output was ok.",
        graph,
        policy=MemoryPolicy(storage_mode="local_only"),
    )

    assert result.skipped_reason is None
    assert result.claim_node_ids
    assert any("Run" in (graph.get_node(cid).text or "") for cid in result.claim_node_ids)


def test_never_store_policy_skips_ingestion():
    graph = InMemoryGraphMemory()
    source = fetch_from_text(
        "manual:skip",
        "Never persist this note.",
        source_type="manual_text",
        title="No Persist",
    )
    result = ingest_research_source(source, graph, policy=MemoryPolicy(storage_mode="never_store"))

    assert result.skipped_reason is not None
    assert graph.all_nodes() == []


def test_research_claim_retrievable_via_graph_context_builder():
    graph = InMemoryGraphMemory()
    ingest_url_text(
        "manual:doc",
        "Inference confidence is high when calibration is stable.",
        graph,
        source_type="manual_text",
        policy=MemoryPolicy(storage_mode="local_only"),
    )

    packet = GraphContextBuilder(graph).build("calibration")
    assert packet.facts
    assert any("calibration" in fact.text for fact in packet.facts)


def test_research_source_metadata_is_preserved():
    source = fetch_from_text(
        "manual:meta",
        "Manual claim with provenance fields.",
        source_type="manual_text",
        title="Provenance",
    )
    doc = research_source_to_document(source)
    assert doc.metadata["uri"] == source.uri
    assert doc.metadata["title"] == source.title
    assert doc.metadata["source_type"] == source.source_type


def test_tests_do_not_call_live_fetch():
    graph = InMemoryGraphMemory()

    def _failing_fetch(_: str, **_kw: object) -> ResearchSource:
        raise AssertionError("live fetch should not be used in tests")

    # Use explicit monkeypatch in case implementation drifts toward fetch_url.
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr(source_fetcher, "fetch_url", _failing_fetch)
        ingest_url_text(
            "manual:txt",
            "No network access path should run.",
            graph,
            policy=MemoryPolicy(storage_mode="local_only"),
        )
