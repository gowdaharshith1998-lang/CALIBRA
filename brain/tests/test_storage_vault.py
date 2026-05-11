"""Tests for local memory vault and serialization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from brain.evolution import EvolutionLog, LearningEvent
from brain.graph_memory import GraphEdge, GraphNode, InMemoryGraphMemory
from brain.storage import LocalVault, MemoryPolicy
from brain.storage import deserialize_graph_node, deserialize_learning_event, serialize_graph_node


def _node(node_id: str, text: str, *, trust: float = 0.5, confidence: float = 0.5) -> GraphNode:
    return GraphNode(
        id=node_id,
        node_type="belief",
        text=text,
        trust=trust,
        confidence=confidence,
    )


def _edge(edge_id: str, source: str, target: str, *, edge_type: str = "supports", weight: float = 1.0) -> GraphEdge:
    return GraphEdge(
        id=edge_id,
        source_id=source,
        target_id=target,
        edge_type=edge_type,
        weight=weight,
    )


def _event(event_id: str, summary: str) -> LearningEvent:
    return LearningEvent(
        id=event_id,
        event_type="query_answered",
        created_at=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        summary=summary,
        node_ids=("n1", "n2"),
    )


def test_memory_policy_blocks_never_store():
    policy = MemoryPolicy(storage_mode="never_store")
    assert policy.can_store_locally() is False
    assert policy.can_sync_cloud() is False
    assert policy.requires_approval() is False


def test_memory_policy_blocks_expired_policy():
    policy = MemoryPolicy(
        storage_mode="local_only",
        expires_at=datetime.now(timezone.utc) - timedelta(seconds=10),
    )
    assert policy.is_expired() is True
    assert policy.can_store_locally() is False


def test_graph_node_edge_round_trip(tmp_path):
    vault = LocalVault(tmp_path / "vault")
    graph = InMemoryGraphMemory()
    graph.add_node(_node("n1", "alpha"))
    graph.add_node(_node("n2", "beta"))
    graph.add_edge(_edge("n1-n2", "n1", "n2"))

    vault.save_graph(graph)
    loaded = vault.load_graph()

    assert len(loaded.all_nodes()) == 2
    assert len(loaded.all_edges()) == 1
    assert loaded.get_node("n1") is not None
    assert loaded.get_node("n1") and loaded.get_node("n1") == graph.get_node("n1")
    assert loaded.all_edges()[0].id == "n1-n2"


def test_learning_events_round_trip(tmp_path):
    vault = LocalVault(tmp_path / "vault")
    log = EvolutionLog()
    log.append(_event("e1", "first"))
    log.append(_event("e2", "second"))

    vault.save_evolution_log(log)
    loaded = vault.load_evolution_log()
    ids = [event.id for event in loaded.list()]
    assert ids == ["e1", "e2"]
    assert all(event.created_at.tzinfo == timezone.utc for event in loaded.list())


def test_complex_amplitude_survives_serialization(tmp_path):
    node = _node("n1", "quantum")
    node.amplitude = 0.2 + 0.4j
    serialized = serialize_graph_node(node)
    restored = deserialize_graph_node(serialized)
    assert restored.amplitude == 0.2 + 0.4j


def test_memory_vault_round_trip_respects_snapshot(tmp_path):
    vault = LocalVault(tmp_path / "vault")
    graph = InMemoryGraphMemory()
    graph.add_node(_node("n1", "alpha"))
    log = EvolutionLog()
    log.append(_event("e1", "snapshot"))

    snapshot = vault.export_snapshot(graph, log, metadata={"kind": "unit-test"})
    imported_graph, imported_log = vault.import_snapshot(snapshot)

    assert imported_graph.get_node("n1") is not None
    assert imported_log.get("e1") is not None
    assert snapshot.version == "1.0.0"
    assert snapshot.created_at.tzinfo is not None
