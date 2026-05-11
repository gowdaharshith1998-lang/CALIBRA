"""Runtime-level integration checks for skill compiler and context retrieval."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.context import GraphContextBuilder
from brain.evolution import LearningEvent
from brain.graph_memory import InMemoryGraphMemory
from brain.skills import (
    SkillCompiler,
    SkillExecutionPlan,
    SkillExecutor,
    SkillMatch,
    TriggerMatcher,
    graph_node_to_skill,
    skill_to_graph_node,
    write_skill_to_graph,
    validate_generation_success,
)
from brain.skills.skill import Skill


def test_terminal_log_compiles_to_skill_with_generation_validators():
    event = LearningEvent(
        id="lg1",
        event_type="model_output_verified",
        created_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
        summary="model loading",
        output_text="Hello. model loaded. status: ok. local_generation: ok. tests passed.",
    )

    candidates = SkillCompiler().from_learning_events([event])
    assert candidates
    skill = SkillCompiler().compile_skill(candidates[0])

    assert isinstance(skill.id, str)
    assert "model loading" in skill.name.lower()
    assert any("No traceback appears." in validator for validator in skill.validators)
    assert validate_generation_success(event.output_text).passed


def test_written_skill_node_is_in_graph_context():
    graph = InMemoryGraphMemory()
    skill = Skill(
        id="s_ctx",
        name="Smoke test",
        description="Smoke test plan",
        triggers=("smoke", "test"),
        procedure=("Run command", "Check output"),
        stage="verified",
        risk="low",
    )
    write_skill_to_graph(skill, graph)
    packet = GraphContextBuilder(graph).build("smoke")

    assert any("Smoke test" in fact.text for fact in packet.facts)
    restored = graph_node_to_skill(skill_to_graph_node(skill))
    assert isinstance(restored, Skill)
    assert restored.id == skill.id
