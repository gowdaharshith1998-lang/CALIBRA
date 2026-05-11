"""Tests for Phase 28 memory quality and compaction report."""

from __future__ import annotations

from datetime import timezone

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.memory_quality import (
    MemoryQualityReport,
    compact_memory,
    detect_duplicate_claim_groups,
    detect_weak_claims,
    run_memory_quality_report,
)


def test_duplicate_claims_are_grouped():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="a1",
            node_type="belief",
            text="Model inference is stable after patch.",
        )
    )
    graph.add_node(
        GraphNode(
            id="a2",
            node_type="belief",
            text="Model inference is stable after patch.",
        )
    )
    groups = detect_duplicate_claim_groups(graph)
    assert groups == (("a1", "a2"),)


def test_weak_boilerplate_is_flagged():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="w1",
            node_type="belief",
            text="Learn more.",
            trust=0.2,
        )
    )

    weak = detect_weak_claims(graph)
    assert weak
    assert weak[0].node_id == "w1"


def test_evidence_backed_useful_claim_is_kept():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="belief-1",
            node_type="belief",
            text="Model latency is 5 ms in local mode.",
            trust=0.92,
        )
    )
    graph.add_node(
        GraphNode(
            id="evidence-1",
            node_type="evidence",
            text="report evidence",
        )
    )
    graph.add_edge(
        GraphEdge(
            id="belief-1-to-evidence-1",
            source_id="belief-1",
            target_id="evidence-1",
            edge_type="derived_from",
        )
    )

    report = run_memory_quality_report(graph)
    assert report.recommended_actions
    assert any(action.action == "keep" for action in report.recommended_actions)


def test_report_is_deterministic():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="b1",
            node_type="belief",
            text="The benchmark passed.",
            trust=0.3,
        )
    )
    report_1 = run_memory_quality_report(graph)
    report_2 = run_memory_quality_report(graph)
    assert isinstance(report_1, MemoryQualityReport)
    assert report_1 == report_2
