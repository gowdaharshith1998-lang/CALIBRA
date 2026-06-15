"""JSON-safe serialization for graph memory primitives."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from brain.evolution import LearningEvent
from brain.graph_memory import GraphEdge, GraphNode

from .snapshot import MemorySnapshot


def _to_json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, complex):
        return {"real": float(value.real), "imag": float(value.imag)}
    if isinstance(value, tuple):
        return [_to_json_value(item) for item in value]
    if isinstance(value, list):
        return [_to_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    return value


def _from_json_value(value: Any) -> Any:
    if isinstance(value, list):
        return [_from_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _from_json_value(item) for key, item in value.items()}
    return value


def _deserialize_datetime(value: Any) -> datetime:
    if isinstance(value, str):
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    raise TypeError("expected ISO datetime string")


def _deserialize_complex(value: Any) -> complex:
    if isinstance(value, dict) and "real" in value and "imag" in value:
        return complex(float(value["real"]), float(value["imag"]))
    raise TypeError("expected complex object")


def serialize_graph_node(node: GraphNode) -> dict:
    return {
        "id": node.id,
        "node_type": node.node_type,
        "text": node.text,
        "confidence": node.confidence,
        "created_at": _to_json_value(node.created_at),
        "updated_at": _to_json_value(node.updated_at),
        "source_ids": _to_json_value(node.source_ids),
        "metadata": _to_json_value(node.metadata),
        "phase": node.phase,
        "amplitude": _to_json_value(node.amplitude),
        "freshness": node.freshness,
        "trust": node.trust,
    }


def deserialize_graph_node(payload: Mapping[str, Any]) -> GraphNode:
    return GraphNode(
        id=payload["id"],
        node_type=payload["node_type"],
        text=payload["text"],
        confidence=float(payload.get("confidence", 0.5)),
        created_at=_deserialize_datetime(payload["created_at"]),
        updated_at=_deserialize_datetime(payload["updated_at"]),
        source_ids=tuple(payload.get("source_ids", ())),
        metadata=_from_json_value(payload.get("metadata", {})),
        phase=float(payload.get("phase", 0.0)),
        amplitude=_deserialize_complex(payload.get("amplitude", {"real": 1.0, "imag": 0.0})),
        freshness=payload.get("freshness"),
        trust=float(payload.get("trust", 0.5)),
    )


def serialize_graph_edge(edge: GraphEdge) -> dict:
    return {
        "id": edge.id,
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "edge_type": edge.edge_type,
        "weight": edge.weight,
        "confidence": edge.confidence,
        "created_at": _to_json_value(edge.created_at),
        "metadata": _to_json_value(edge.metadata),
    }


def deserialize_graph_edge(payload: Mapping[str, Any]) -> GraphEdge:
    return GraphEdge(
        id=payload["id"],
        source_id=payload["source_id"],
        target_id=payload["target_id"],
        edge_type=payload["edge_type"],
        weight=float(payload.get("weight", 1.0)),
        confidence=float(payload.get("confidence", 0.5)),
        created_at=_deserialize_datetime(payload["created_at"]),
        metadata=_from_json_value(payload.get("metadata", {})),
    )


def serialize_learning_event(event: LearningEvent) -> dict:
    return {
        "id": event.id,
        "event_type": event.event_type,
        "created_at": _to_json_value(event.created_at),
        "summary": event.summary,
        "input_text": event.input_text,
        "output_text": event.output_text,
        "node_ids": _to_json_value(event.node_ids),
        "metadata": _to_json_value(event.metadata),
        "should_train_later": event.should_train_later,
    }


def deserialize_learning_event(payload: Mapping[str, Any]) -> LearningEvent:
    return LearningEvent(
        id=payload["id"],
        event_type=payload["event_type"],
        created_at=_deserialize_datetime(payload["created_at"]),
        summary=payload["summary"],
        input_text=payload.get("input_text"),
        output_text=payload.get("output_text"),
        node_ids=tuple(payload.get("node_ids", ())),
        metadata=_from_json_value(payload.get("metadata", {})),
        should_train_later=bool(payload.get("should_train_later", False)),
    )


def serialize_context_packet(packet: Any) -> dict:
    from brain.context import ContextPacket

    if not isinstance(packet, ContextPacket):
        raise TypeError("packet must be ContextPacket")
    payload = {
        "query": packet.query,
        "facts": [],
        "warnings": list(packet.warnings),
        "missing": list(packet.missing),
        "rationale": packet.rationale,
    }
    for fact in packet.facts:
        payload["facts"].append(
            {
                "node_id": fact.node_id,
                "text": fact.text,
                "confidence": fact.confidence,
                "trust": fact.trust,
                "freshness": fact.freshness,
                "source_ids": _to_json_value(fact.source_ids),
            }
        )
    return payload


def deserialize_context_packet(payload: Mapping[str, Any]):
    from brain.context import ContextFact, ContextPacket

    facts = []
    for raw_fact in payload.get("facts", []):
        facts.append(
            ContextFact(
                node_id=raw_fact["node_id"],
                text=raw_fact["text"],
                confidence=float(raw_fact["confidence"]),
                trust=float(raw_fact["trust"]),
                freshness=raw_fact.get("freshness"),
                source_ids=tuple(raw_fact.get("source_ids", ())),
            )
        )
    return ContextPacket(
        query=payload["query"],
        facts=tuple(facts),
        warnings=tuple(payload.get("warnings", ())),
        missing=tuple(payload.get("missing", ())),
        rationale=payload.get("rationale", ""),
    )


def serialize_snapshot(snapshot: MemorySnapshot) -> dict:
    return {
        "version": snapshot.version,
        "created_at": _to_json_value(snapshot.created_at),
        "nodes": snapshot.nodes,
        "edges": snapshot.edges,
        "learning_events": snapshot.learning_events,
        "metadata": _to_json_value(snapshot.metadata),
    }


def deserialize_snapshot(payload: Mapping[str, Any]) -> MemorySnapshot:
    created_at = payload.get("created_at")
    created_dt = (
        created_at if isinstance(created_at, datetime) else _deserialize_datetime(created_at)
    )
    return MemorySnapshot(
        version=str(payload["version"]),
        created_at=created_dt,
        nodes=list(payload.get("nodes", ())),
        edges=list(payload.get("edges", ())),
        learning_events=list(payload.get("learning_events", ())),
        metadata=_from_json_value(payload.get("metadata", {})),
    )
