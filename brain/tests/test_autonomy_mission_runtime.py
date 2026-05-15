from __future__ import annotations

from brain.autonomy import PlanOnlyMissionRuntime


def test_research_mission_returns_allowed_and_approval_decisions():
    result = PlanOnlyMissionRuntime().plan("research a paper")

    assert result.mission.root_goal.title == "research a paper"
    assert result.allowed_action_ids
    # The research plan composes of search_memory + scrape + context_compile.
    # All three are auto-allowed (scrape became auto-allowed in commit
    # 3a755ce so the desktop research flow stays snappy), so this prompt
    # produces no approval requests. The approval path is exercised by
    # test_approval_request_created_for_high_risk_action with a write-file
    # prompt.
    assert result.approval_requests == ()
    assert all(decision.allowed for decision in result.policy_decisions)


def test_train_model_mission_returns_blocked_action():
    result = PlanOnlyMissionRuntime().plan("train a model")

    assert result.blocked_action_ids
    assert result.policy_decisions[0].blocked is True


def test_approval_request_created_for_high_risk_action():
    result = PlanOnlyMissionRuntime().plan("write file with new notes")

    assert len(result.approval_requests) == 1
    assert result.approval_requests[0].risk == "high"


def test_autonomy_log_records_planning_event():
    runtime = PlanOnlyMissionRuntime()

    runtime.plan("summarize context")

    assert runtime.autonomy_log.list(event_type="mission_planned")


def test_no_execution_happens():
    result = PlanOnlyMissionRuntime().plan("debug failing tests")

    assert all(action.status != "executed" for action in result.mission.planned_actions)
