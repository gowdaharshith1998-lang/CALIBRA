"""Tests for learning log and reality helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from brain.evolution import EvolutionLog, LearningEvent
from brain.reality import default_expiry_seconds, is_expired, SourceTrust, trust_for_source_type, TruthPacket


def test_evolution_log_append_list_get():
    log = EvolutionLog()
    e1 = LearningEvent(
        id="e1",
        event_type="query_answered",
        created_at=datetime.now(timezone.utc),
        summary="one",
    )
    e2 = LearningEvent(
        id="e2",
        event_type="belief_observed",
        created_at=datetime.now(timezone.utc),
        summary="two",
    )
    log.append(e1)
    log.append(e2)
    assert len(log.list()) == 2
    assert log.list(event_type="belief_observed") == [e2]
    assert log.get("e1") == e1


def test_freshness_expiry():
    observed = datetime.now(timezone.utc) - timedelta(seconds=120)
    assert is_expired(observed, "live", now=datetime.now(timezone.utc))
    assert not is_expired(observed, "streaming", now=observed + timedelta(seconds=2))


def test_source_trust_scale():
    assert trust_for_source_type("official_api") == 0.95
    assert trust_for_source_type("random_web") == 0.40
    assert trust_for_source_type("unknown") == 0.50


def test_truth_packet_to_graph_node():
    packet = TruthPacket(
        claim="water is wet",
        source_id="obs1",
        observed_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        freshness="static",
        confidence=0.91,
        trust=0.88,
    )
    node = packet.to_graph_node()
    assert node.text == "water is wet"
    assert node.node_type == "belief"
    assert node.source_ids == ("obs1",)
    assert node.confidence == 0.91


def test_learning_event_normalizes_naive_created_at_to_utc():
    event = LearningEvent(
        id="naive",
        event_type="query_answered",
        created_at=datetime(2026, 1, 1, 12, 0, 0),
        summary="naive timestamp test",
    )
    assert event.created_at.tzinfo is not None
    assert event.created_at.tzinfo == timezone.utc
