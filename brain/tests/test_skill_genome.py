"""Tests for skill candidate derivation and lifecycle management."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.evolution import LearningEvent
from brain.graph_memory import GraphNode
from brain.skills import (
    Skill,
    SkillCompiler,
    SkillExecutionPlan,
    SkillExecutor,
    graph_node_to_skill,
    skill_to_graph_node,
    validate_generation_success,
    validate_skill_has_steps,
    validate_skill_has_triggers,
    validate_no_exception_text,
    validate_text_contains,
)


def test_skill_promotions_follow_rules():
    skill = Skill(
        id="s1",
        name="Smoke test",
        description="Run smoke check.",
        triggers=("smoke", "check"),
        procedure=("run tests", "assert pass"),
        risk="low",
    )

    assert skill.stage == "candidate"
    skill.record_success()
    assert skill.promote_if_ready() == "verified"
    skill.record_success()
    skill.record_success()
    assert skill.promote_if_ready() == "precise"
    skill.record_success()
    skill.record_success()
    skill.record_success()
    skill.record_success()
    skill.recompute_reliability()
    assert skill.promote_if_ready() == "reflex"
    assert skill.is_reflex_ready()


def test_skill_deprecates_with_many_failures():
    skill = Skill(
        id="s2",
        name="Failing run",
        description="Unstable behavior.",
        triggers=("run",),
        procedure=("execute",),
        risk="high",
        reliability=0.3,
    )
    skill.record_failure()
    skill.record_failure()
    skill.record_failure()
    skill.recompute_reliability()
    assert skill.promote_if_ready() == "deprecated"


def test_skill_candidate_from_learning_event():
    compiler = SkillCompiler()
    event = LearningEvent(
        id="e1",
        event_type="skill_candidate",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        summary="Debug run failed then fixed",
        output_text="Tests passed after retry.",
    )

    candidates = compiler.from_learning_events([event])
    assert len(candidates) == 1
    assert candidates[0].source_event_ids == ("e1",)
    skill = compiler.compile_skill(candidates[0])
    assert skill.id == candidates[0].id


def test_skill_candidate_from_graph_node():
    compiler = SkillCompiler()
    node = GraphNode(
        id="n1",
        node_type="belief",
        text="The patch was fixed and tests passed after running retry steps.",
    )

    candidates = compiler.from_graph_nodes([node])
    assert candidates
    assert "fixed" in candidates[0].evidence_text


def test_trigger_matcher_selects_relevant_skill():
    from brain.skills.trigger_matcher import TriggerMatcher

    skill_a = Skill(
        id="a",
        name="Install",
        description="install dependencies",
        triggers=("install", "pip"),
        procedure=("run pip install",),
        risk="low",
        stage="precise",
        reliability=0.77,
    )
    skill_b = Skill(
        id="b",
        name="Model check",
        description="run model checks",
        triggers=("debug", "model"),
        procedure=("run tests",),
        risk="low",
        stage="candidate",
        reliability=0.4,
    )

    matcher = TriggerMatcher()
    hits = matcher.match("How do I install package safely?", [skill_a, skill_b], limit=2)
    assert hits[0].skill_id == "a"


def test_validators_cover_basic_rules():
    assert validate_text_contains("status: ok passed", ("status: ok", "passed")).passed
    assert not validate_text_contains("status: ok", ("failed",)).passed
    assert validate_no_exception_text("No problems found.").passed
    assert not validate_no_exception_text("Traceback occurred").passed

    skill = Skill(
        id="s3",
        name="ok",
        description="desc",
        triggers=("a",),
        procedure=("step 1",),
    )
    assert validate_skill_has_steps(skill).passed
    assert validate_skill_has_triggers(skill).passed
    assert validate_generation_success("Hello status: ok local_generation: ok passed").passed
    assert not validate_generation_success("Hello failed status: ok").passed


def test_skill_executor_returns_plan_only():
    executor = SkillExecutor()
    skill = Skill(
        id="s4",
        name="high risk",
        description="do risky step",
        triggers=("risk",),
        procedure=("do x", "do y"),
        risk="high",
    )
    plan = executor.plan(skill, "run risky step")

    assert isinstance(plan, SkillExecutionPlan)
    assert plan.skill_id == "s4"
    assert plan.requires_human_review


def test_skill_graph_roundtrip_from_graph_node():
    skill = Skill(
        id="roundtrip",
        name="Install deps",
        description="Install package dependencies.",
        triggers=("install", "deps"),
        procedure=("run pip install", "run tests"),
        validators=("no exception text",),
        risk="low",
        stage="verified",
        reliability=0.86,
    )

    node = skill_to_graph_node(skill)
    assert node.node_type == "skill"
    restored = graph_node_to_skill(node)

    assert restored.id == skill.id
    assert restored.name == skill.name
    assert restored.triggers == skill.triggers
    assert restored.procedure == skill.procedure
