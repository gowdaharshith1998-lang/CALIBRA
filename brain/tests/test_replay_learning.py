"""Tests for replay scanning and offline learning artifacts."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone, timedelta

from brain.evolution import EvolutionLog, LearningEvent
from brain.graph_memory import GraphNode, InMemoryGraphMemory
from brain.replay import MemoryReplay, ReplayScanner, TrainingCandidate
from brain.replay import ReplayResult


def _event(
    event_id: str,
    summary: str,
    output_text: str,
    *,
    event_type: str = "model_output_verified",
    confidence: float = 0.75,
) -> LearningEvent:
    return LearningEvent(
        id=event_id,
        event_type=event_type,
        created_at=datetime.now(timezone.utc),
        summary=summary,
        output_text=output_text,
        metadata={"confidence": confidence},
    )


def test_successful_learning_events_create_skill_candidate_replay():
    scanner = ReplayScanner()
    events = scanner.scan_learning_events(
        [
            _event("e1", "Issue fixed", "Now it is fixed and passed."),
        ]
    )
    assert any(event.replay_type == "skill_candidate" for event in events)


def test_stale_or_low_trust_nodes_create_memory_review_events():
    scanner = ReplayScanner()
    node = GraphNode(
        id="n1",
        node_type="belief",
        text="Model latency is stable",
        trust=0.2,
        freshness="live",
        updated_at=datetime.now(timezone.utc) - timedelta(minutes=10),
    )
    events = scanner.scan_graph_nodes([node])
    assert any(event.replay_type == "memory_review" for event in events)


def test_error_learning_events_create_immune_repair_events():
    scanner = ReplayScanner()
    events = scanner.scan_learning_events(
        [
            _event("e2", "failed run", "Error: Traceback occurred."),
        ]
    )
    assert any(event.replay_type == "immune_repair" for event in events)


def test_memory_replay_collects_events_and_recommendations():
    log = EvolutionLog()
    log.append(_event("e3", "Issue fixed", "Fixed and passed", confidence=0.95))
    graph = InMemoryGraphMemory()
    graph.add_node(
        GraphNode(
            id="n2",
            node_type="belief",
            text="Cached value changed.",
            trust=0.2,
            freshness="live",
            updated_at=datetime.now(timezone.utc),
        )
    )

    result = MemoryReplay().run(graph, log=log)

    assert isinstance(result, ReplayResult)
    assert result.recommended_actions
    assert any(action in {"inspect_memory", "prepare_training_data"} for action in result.recommended_actions)


def test_training_candidate_dataclass_roundtrip():
    candidate = TrainingCandidate(
        id="tc1",
        input_text="What is the bug?",
        target_text="A clear fix was applied.",
        candidate_type="belief_extraction",
        confidence=0.91,
        source_event_ids=("e1",),
    )

    payload = asdict(candidate)
    restored = TrainingCandidate(**payload)
    assert restored.id == candidate.id
    assert restored.candidate_type == candidate.candidate_type
