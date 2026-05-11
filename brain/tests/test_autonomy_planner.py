from __future__ import annotations

from brain.autonomy import Goal, GoalStack, MissionPlanner


def test_research_goal_creates_read_only_research_intents():
    mission = MissionPlanner().plan("research a paper about calibration")
    action_types = [action.intent.action_type for action in mission.planned_actions]

    assert "search_memory" in action_types
    assert "fetch_url" in action_types or "read_file" in action_types
    assert "compile_context" in action_types


def test_memory_goal_creates_ingest_text_intent():
    mission = MissionPlanner().plan("remember this useful memory")

    assert [action.intent.action_type for action in mission.planned_actions] == [
        "ingest_text"
    ]


def test_debug_goal_creates_context_and_skill_planning_intents():
    mission = MissionPlanner().plan("debug failing tests")
    action_types = [action.intent.action_type for action in mission.planned_actions]

    assert action_types == ["compile_context", "search_memory"]
    assert mission.planned_actions[1].intent.metadata["plan_only"] is True


def test_train_goal_creates_critical_blocked_intent():
    mission = MissionPlanner().plan("fine-tune and train SmolLM2")
    action = mission.planned_actions[0]

    assert action.intent.action_type == "train_model"
    assert action.intent.risk == "critical"
    assert action.status == "blocked"


def test_goal_stack_supports_add_status_and_children():
    stack = GoalStack()
    root = stack.add(Goal(id="goal-1", title="Root", description="root"))
    child = stack.add(
        Goal(id="goal-2", title="Child", description="child", parent_id=root.id)
    )

    assert stack.get(root.id) == root
    assert stack.children(root.id) == [child]
    assert stack.mark_status(child.id, "complete").status == "complete"
    assert stack.list(status="complete") == [child]


def test_mission_includes_root_goal_and_planned_actions():
    mission = MissionPlanner().plan("summarize context")

    assert mission.root_goal.title == "summarize context"
    assert mission.goals[0] == mission.root_goal
    assert len(mission.planned_actions) == 2
