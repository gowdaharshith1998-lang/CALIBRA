"""Tests for privacy-sensitive memory controls."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.graph_memory import GraphNode, InMemoryGraphMemory
from brain.ingestion import ingest_conversation
from brain.storage import MemoryPolicy
from brain.privacy import (
    ApprovalQueue,
    MemoryApprovalItem,
    SensitivityClassifier,
    find_nodes_for_delete,
    mark_nodes_deleted,
    propose_policy_for_text,
    should_auto_store,
)


def _policy_item() -> MemoryApprovalItem:
    return MemoryApprovalItem(
        id="item-1",
        text="needs approval",
        proposed_policy=MemoryPolicy(storage_mode="cloud_sync", sensitivity="high"),
        created_at=datetime.now(timezone.utc),
        source_type="manual_note",
        reason="risk check",
    )


def test_secret_and_high_classification():
    classifier = SensitivityClassifier()
    assert classifier.classify("OPENAI_API_KEY=sk-1234abcd") == "secret"
    assert classifier.classify("Medical report says patient has ...") == "high"


def test_generic_project_text_can_be_low_or_medium():
    classifier = SensitivityClassifier()
    assert classifier.classify("I refactored the module and fixed tests.") in {"low", "medium"}


def test_approval_queue_transitions():
    q = ApprovalQueue()
    item = _policy_item()
    q.add(item)

    assert len(q.list("pending")) == 1
    approved = q.approve("item-1", storage_mode="local_only")
    assert approved is not None and approved.status == "approved"
    assert approved.proposed_policy.user_approved is True
    assert approved.proposed_policy.storage_mode == "local_only"

    rejected_item = MemoryApprovalItem(
        id="item-2",
        text="reject this",
        proposed_policy=MemoryPolicy(storage_mode="cloud_sync", sensitivity="high"),
        created_at=datetime.now(timezone.utc),
        source_type="manual_note",
        reason="declined",
    )
    q.add(rejected_item)
    assert q.reject("item-2") is not None
    assert q.list("rejected")[0].status == "rejected"


def test_delete_request_marks_nodes():
    graph = InMemoryGraphMemory()
    graph.add_node(GraphNode(id="n1", node_type="belief", text="alpha beta"))
    graph.add_node(GraphNode(id="n2", node_type="belief", text="gamma delta"))
    ids = find_nodes_for_delete(graph, "alpha")
    assert ids == ["n1"]

    changed = mark_nodes_deleted(graph, ids, reason="cleanup")
    assert changed == ["n1"]
    node = graph.get_node("n1")
    assert node is not None
    assert node.metadata.get("deleted") is True
    assert node.metadata.get("delete_reason") == "cleanup"


def test_auto_store_policy_rules():
    assert should_auto_store(MemoryPolicy(storage_mode="local_only", sensitivity="low")) is True
    assert should_auto_store(MemoryPolicy(storage_mode="never_store", sensitivity="low")) is False
    assert should_auto_store(MemoryPolicy(storage_mode="cloud_sync", sensitivity="high")) is False
    assert should_auto_store(MemoryPolicy(storage_mode="local_only", sensitivity="secret")) is False


def test_ingestion_respects_policy_from_proposal():
    graph = InMemoryGraphMemory()
    policy = propose_policy_for_text("This legal note must stay private", source_type="manual_note")
    result = ingest_conversation(
        [{"role": "user", "content": "This legal note must stay private"}],
        graph,
        policy=policy,
    )
    assert result.skipped_reason is not None
