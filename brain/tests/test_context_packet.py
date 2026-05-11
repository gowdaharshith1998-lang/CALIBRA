"""Tests for context packet compilation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from brain.context import ContextFact, ContextPacket, GraphContextBuilder
from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.reality.freshness import default_expiry_seconds


def test_context_packet_to_prompt():
    packet = ContextPacket(
        query="query",
        facts=(
            ContextFact(
                node_id="n1",
                text="alpha fact",
                confidence=0.82,
                trust=0.91,
            ),
        ),
        warnings=("low trust",),
        missing=("x",),
    )
    prompt = packet.to_prompt()
    assert "CALIBRA CONTEXT PACKET" in prompt
    assert "alpha fact" in prompt
    assert "Warnings:" in prompt
    assert "Use this context" in prompt


def test_graph_context_builder_includes_facts():
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="n1",
            node_type="belief",
            text="alpha fact",
            confidence=0.7,
            trust=0.6,
        )
    )
    graph.add_node(
        GraphNode(
            id="n2",
            node_type="belief",
            text="beta story",
            confidence=0.4,
            trust=0.5,
        )
    )
    graph.add_edge(
        GraphEdge(
            id="n1-n2",
            source_id="n1",
            target_id="n2",
            edge_type="contradicts",
            confidence=0.8,
        )
    )

    builder = GraphContextBuilder(graph)
    packet = builder.build("alpha", limit=5)
    assert packet.facts
    assert packet.facts[0].node_id == "n1"
    assert "n1" in "".join(packet.warnings)


def test_context_builder_flags_low_trust_and_stale_nodes():
    graph = InMemoryGraphMemory()
    old = datetime.now(timezone.utc) - timedelta(seconds=default_expiry_seconds("live") + 10)
    graph.add_node(
        GraphNode(
            id="old",
            node_type="belief",
            text="alpha stale",
            confidence=0.8,
            trust=0.5,
            freshness="live",
            updated_at=old,
        )
    )
    builder = GraphContextBuilder(graph)
    packet = builder.build("alpha")
    assert any("stale" in warn.lower() for warn in packet.warnings)
    assert any("low trust" in warn.lower() for warn in packet.warnings)
