"""Filesystem vault for graph memory and evolution logs."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain.evolution import EvolutionLog
from brain.graph_memory import InMemoryGraphMemory

from .memory_policy import MemoryPolicy
from .serializers import (
    deserialize_graph_edge,
    deserialize_graph_node,
    deserialize_learning_event,
    serialize_graph_edge,
    serialize_graph_node,
    serialize_learning_event,
    serialize_snapshot,
)
from .snapshot import MemorySnapshot


def _snapshot_file_path(timestamp: datetime) -> str:
    return timestamp.strftime("memory_snapshot_%Y%m%dT%H%M%S_%fZ.json")


def _atomic_write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


class LocalVault:
    """Persist Calibra memory in a local file layout."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser()

    def graph_nodes_path(self) -> Path:
        return self.root / "graph_nodes.json"

    def graph_edges_path(self) -> Path:
        return self.root / "graph_edges.json"

    def learning_events_path(self) -> Path:
        return self.root / "learning_events.json"

    def snapshots_dir(self) -> Path:
        return self.root / "snapshots"

    def _load_json_list(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        return [item for item in raw if isinstance(item, dict)]

    def _load_nodes(self) -> list[dict]:
        path = self.graph_nodes_path()
        return self._load_json_list(path)

    def _load_edges(self) -> list[dict]:
        path = self.graph_edges_path()
        return self._load_json_list(path)

    def _load_events(self) -> list[dict]:
        path = self.learning_events_path()
        return self._load_json_list(path)

    def save_graph(self, graph: InMemoryGraphMemory, policy: MemoryPolicy | None = None) -> None:
        if policy is not None and not policy.can_store_locally():
            return
        nodes = [serialize_graph_node(node) for node in graph.all_nodes()]
        edges = [serialize_graph_edge(edge) for edge in graph.all_edges()]
        _atomic_write(self.graph_nodes_path(), nodes)
        _atomic_write(self.graph_edges_path(), edges)

    def load_graph(self) -> InMemoryGraphMemory:
        graph = InMemoryGraphMemory()
        nodes_by_id = {}
        for node_data in self._load_nodes():
            node = deserialize_graph_node(node_data)
            graph.add_node(node)
            nodes_by_id[node.id] = node
        for edge_data in self._load_edges():
            edge = deserialize_graph_edge(edge_data)
            if edge.source_id not in nodes_by_id or edge.target_id not in nodes_by_id:
                continue
            graph.add_edge(edge)
        return graph

    def save_evolution_log(self, log: EvolutionLog, policy: MemoryPolicy | None = None) -> None:
        if policy is not None and not policy.can_store_locally():
            return
        serialized = [serialize_learning_event(event) for event in log.list()]
        _atomic_write(self.learning_events_path(), serialized)

    def load_evolution_log(self) -> EvolutionLog:
        log = EvolutionLog()
        for event_data in self._load_events():
            log.append(deserialize_learning_event(event_data))
        return log

    def export_snapshot(
        self,
        graph: InMemoryGraphMemory,
        log: EvolutionLog,
        metadata: dict | None = None,
    ) -> MemorySnapshot:
        snapshot = MemorySnapshot(
            version="1.0.0",
            created_at=datetime.now(UTC),
            nodes=[serialize_graph_node(node) for node in graph.all_nodes()],
            edges=[serialize_graph_edge(edge) for edge in graph.all_edges()],
            learning_events=[serialize_learning_event(event) for event in log.list()],
            metadata=dict(metadata or {}),
        )
        self.snapshots_dir().mkdir(parents=True, exist_ok=True)
        snapshot_path = self.snapshots_dir() / _snapshot_file_path(snapshot.created_at)
        _atomic_write(snapshot_path, serialize_snapshot(snapshot))
        return snapshot

    def import_snapshot(
        self, snapshot: MemorySnapshot | dict
    ) -> tuple[InMemoryGraphMemory, EvolutionLog]:
        if isinstance(snapshot, dict):
            from .serializers import deserialize_snapshot

            snapshot = deserialize_snapshot(snapshot)
        graph = InMemoryGraphMemory()
        for node_data in snapshot.nodes:
            graph.add_node(deserialize_graph_node(node_data))
        for edge_data in snapshot.edges:
            edge = deserialize_graph_edge(edge_data)
            if graph.get_node(edge.source_id) and graph.get_node(edge.target_id):
                graph.add_edge(edge)
        log = EvolutionLog()
        for event_data in snapshot.learning_events:
            log.append(deserialize_learning_event(event_data))
        return graph, log
