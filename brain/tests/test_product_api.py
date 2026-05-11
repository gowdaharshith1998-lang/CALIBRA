"""Tests for Phase 30 runtime/status API payloads."""

from __future__ import annotations

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.product_api import build_overview, build_model_summary, build_runtime_status
from brain.product_api.runtime_status import run_smoke
from brain.models import LocalModelManager


def test_overview_includes_required_sections():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="belief-1",
            node_type="belief",
            text="Model smoke test passed.",
            trust=0.8,
        )
    )
    graph.add_node(
        GraphNode(
            id="evidence-1",
            node_type="evidence",
            text="smoke source",
        )
    )
    graph.add_edge(
        GraphEdge(
            id="belief-1->evidence-1",
            source_id="belief-1",
            target_id="evidence-1",
            edge_type="derived_from",
        )
    )

    payload = build_overview(graph=graph)
    assert set(payload.keys()) >= {"memory", "immune", "skills", "models", "autonomy"}


def test_model_summary_includes_active_smollm2_profile():
    manager = LocalModelManager()
    try:
        manager.set_active("smollm2")
    except KeyError:
        pass

    summary = build_model_summary(manager)
    assert "active_model_id" in summary
    assert summary["active_model_id"] == "smollm2"
    assert any(model["id"] == "smollm2" for model in summary["models"])


def test_memory_summary_counts_nodes_edges():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="belief-1",
            node_type="belief",
            text="One",
        )
    )
    graph.add_node(
        GraphNode(
            id="belief-2",
            node_type="belief",
            text="Two",
        )
    )
    graph.add_node(
        GraphNode(
            id="evidence-1",
            node_type="evidence",
            text="source",
        )
    )
    graph.add_edge(
        GraphEdge(
            id="belief-1->evidence-1",
            source_id="belief-1",
            target_id="evidence-1",
            edge_type="derived_from",
        )
    )

    payload = build_runtime_status(graph=graph)["memory_graph_summary"]
    assert payload["node_count"] == 3
    assert payload["edge_count"] == 1


def test_runtime_status_smoke_reports_ok():
    payload = run_smoke()
    assert payload["status"] == "ok"
