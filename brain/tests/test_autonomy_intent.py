from __future__ import annotations

from datetime import datetime

import pytest

from brain.autonomy import (
    ActionIntent,
    ApprovalLedger,
    ApprovalRequest,
    make_intent,
    risk_rank,
)


def test_low_risk_memory_search_intent_does_not_require_approval():
    intent = make_intent(
        "search_memory",
        description="search memory for relevant context",
        goal_id="goal-1",
    )

    assert intent.risk == "low"
    assert intent.requires_approval is False
    assert intent.tools_needed == ("memory_search",)


def test_high_risk_write_intent_requires_approval():
    intent = make_intent("write_file", description="write a file")

    assert intent.risk == "high"
    assert intent.requires_approval is True


def test_critical_train_and_delete_intents_require_approval():
    train = make_intent("train_model", description="train a model")
    delete = make_intent("delete_file", description="delete a file")

    assert train.risk == "critical"
    assert train.requires_approval is True
    assert delete.risk == "critical"
    assert delete.requires_approval is True


def test_naive_timestamps_normalize_utc():
    intent = ActionIntent(
        id="intent-1",
        goal_id=None,
        action_type="compile_context",
        description="compile context",
        risk="low",
        reversible="reversible",
        requires_approval=False,
        created_at=datetime(2026, 5, 11, 10, 0, 0),
    )

    assert intent.created_at.tzinfo is not None
    assert intent.created_at.utcoffset().total_seconds() == 0


def test_approval_ledger_transitions_approve_reject():
    ledger = ApprovalLedger()
    request = ApprovalRequest(
        id="approval-1",
        intent_id="intent-1",
        reason="write_file requires approval",
        risk="high",
    )

    ledger.add(request)
    assert ledger.get("approval-1") == request
    assert ledger.approve("approval-1").status == "approved"
    assert ledger.reject("approval-1").status == "rejected"
    assert ledger.list(status="rejected") == [request]


def test_invalid_action_or_risk_raises():
    with pytest.raises(ValueError):
        make_intent("not_real", description="invalid")

    with pytest.raises(ValueError):
        risk_rank("not_real")

    with pytest.raises(ValueError):
        ActionIntent(
            id="intent-1",
            goal_id=None,
            action_type="run_command",
            description="run command",
            risk="high",
            reversible="unknown",
            requires_approval=False,
        )
