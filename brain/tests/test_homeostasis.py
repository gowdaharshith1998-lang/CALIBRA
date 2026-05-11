from __future__ import annotations

from datetime import datetime, timedelta, timezone

from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.homeostasis import (
    StabilityMonitor,
    compute_cognitive_temperature,
    compute_contradiction_pressure,
    compute_low_trust_ratio,
    compute_memory_metabolism,
)


def test_contradiction_graph_raises_pressure():
    graph = InMemoryGraphMemory()
    graph.add_node(GraphNode("n1", "belief", "one claim"))
    graph.add_node(GraphNode("n2", "belief", "conflicting claim"))
    graph.add_edge(GraphEdge("e1", "n1", "n2", "contradicts"))

    signal = compute_contradiction_pressure(graph)

    assert signal.severity in {"watch", "unstable", "critical"}
    assert signal.value > 0


def test_low_trust_nodes_raise_signal():
    graph = InMemoryGraphMemory()
    graph.add_node(GraphNode("n1", "belief", "low trust", trust=0.2))
    graph.add_node(GraphNode("n2", "belief", "high trust", trust=0.9))

    signal = compute_low_trust_ratio(graph)

    assert signal.value == 0.5
    assert signal.severity == "watch"


def test_stale_and_quarantined_nodes_raise_memory_metabolism():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            "n1",
            "belief",
            "stale fact",
            updated_at=datetime.now(timezone.utc) - timedelta(days=45),
            freshness="P7D",
        )
    )
    graph.add_node(
        GraphNode(
            "n2",
            "belief",
            "quarantined fact",
            metadata={"immune_state": "quarantined"},
        )
    )

    signal = compute_memory_metabolism(graph)

    assert signal.value == 1.0
    assert signal.severity in {"unstable", "critical"}


def test_temperature_aggregates_instability():
    graph = InMemoryGraphMemory()
    graph.add_node(GraphNode("n1", "belief", "low trust", trust=0.1))
    low_trust = compute_low_trust_ratio(graph)
    temperature = compute_cognitive_temperature([low_trust])

    assert temperature.name == "cognitive_temperature"
    assert temperature.value >= low_trust.value


def test_stability_monitor_returns_recommended_actions():
    graph = InMemoryGraphMemory()
    graph.add_node(GraphNode("n1", "belief", "low trust", trust=0.1))

    report = StabilityMonitor().inspect(graph)

    assert report.signals
    assert "review_low_trust_memory" in report.recommended_actions
