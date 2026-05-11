"""Replay coordinator for graph and learning artifacts."""

from __future__ import annotations

from hashlib import sha1
from datetime import datetime, timezone

from brain.evolution import EvolutionLog
from brain.graph_memory import InMemoryGraphMemory

from .replay_event import ReplayEvent
from .replay_result import ReplayResult
from .replay_scanner import ReplayScanner


def _result_id(*parts: str) -> str:
    return f"replay-result-{sha1('|'.join(parts).encode('utf-8')).hexdigest()[:16]}"


class MemoryReplay:
    def __init__(self, scanner: ReplayScanner | None = None) -> None:
        self.scanner = scanner or ReplayScanner()

    def run(
        self,
        graph: InMemoryGraphMemory,
        log: EvolutionLog | None = None,
    ) -> ReplayResult:
        events: list[ReplayEvent] = []

        graph_nodes = graph.all_nodes()
        events.extend(self.scanner.scan_graph_nodes(graph_nodes))

        if log is not None:
            events.extend(self.scanner.scan_learning_events(log.list()))

        event_types = tuple(event.replay_type for event in events)
        recommendations: list[str] = []
        if "memory_review" in event_types:
            recommendations.append("inspect_memory")
        if "skill_candidate" in event_types:
            recommendations.append("review_skill_candidates")
        if "immune_repair" in event_types:
            recommendations.append("execute_immune_repair")
        if "training_candidate" in event_types:
            recommendations.append("prepare_training_data")
        if not recommendations:
            recommendations.append("no_action")

        return ReplayResult(
            id=_result_id("memory", str(len(graph_nodes)), str(datetime.now(timezone.utc).isoformat())),
            created_at=datetime.now(timezone.utc),
            events=tuple(events),
            recommended_actions=tuple(dict.fromkeys(recommendations)),
            metadata={"graph_nodes": len(graph_nodes), "event_count": len(events)},
        )
