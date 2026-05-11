"""Integration coverage for Phases 11-15 components."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.context import GraphContextBuilder
from brain.evolution import EvolutionLog
from brain.graph_memory import InMemoryGraphMemory
from brain.immune import evaluate_poison_text, evaluate_staleness
from brain.replay import MemoryReplay, ReplayScanner, SkillReplay, TrainingCandidate
from brain.research import ingest_github_readme_text
from brain.storage import MemoryPolicy
from brain.skills import SkillCompiler, SkillExecutor, write_skill_to_graph
from brain.teachers import DatasetBuilder, TeacherTask
from brain.teachers.teacher import TeacherModel
from brain.teachers.teacher_council import TeacherCouncil
from brain.teachers.teacher_response import TeacherResponse
from brain.evolution import LearningEvent


def test_breakthrough_wave_end_to_end():
    graph = InMemoryGraphMemory()
    ingestion = ingest_github_readme_text(
        "https://github.com/example/repo",
        "Patch applied. Steps: run tests. This passed and is now fixed.",
        graph,
        policy=MemoryPolicy(storage_mode="local_only"),
    )
    assert ingestion.skipped_reason is None
    assert graph.all_nodes()

    immunity_profiles = []
    source_nodes = graph.all_nodes()
    for node in source_nodes:
        immunity_profiles.append(evaluate_poison_text(node))
        immunity_profiles.append(evaluate_staleness(node))

    compiler = SkillCompiler()
    node_candidates = compiler.from_graph_nodes(source_nodes)
    assert node_candidates, "expected at least one candidate"

    skill = compiler.compile_skill(node_candidates[0])
    skill.record_success()
    skill_node = write_skill_to_graph(skill, graph)
    assert skill_node.id == skill.id
    assert graph.get_node(skill.id) is not None

    log = EvolutionLog()
    log.append(
        LearningEvent(
            id="run1",
            event_type="model_output_verified",
            created_at=datetime.now(timezone.utc),
            summary="Run fixed",
            output_text="Local generation ok. status: ok. tests passed.",
            metadata={"confidence": 0.94},
        )
    )

    scanner = ReplayScanner()
    graph_events = scanner.scan_graph_nodes(graph.all_nodes())
    event_events = scanner.scan_learning_events(log.list())
    replay_events = graph_events + event_events

    skill_replay = SkillReplay().run([skill])
    memory_replay = MemoryReplay().run(graph, log=log)
    assert skill_replay.events
    assert memory_replay.events

    training_candidates = [
        evt.metadata["candidate"]
        for evt in replay_events
        if evt.replay_type == "training_candidate" and isinstance(evt.metadata.get("candidate"), TrainingCandidate)
    ]
    assert len(training_candidates) == 1
    candidate = training_candidates[0]
    dataset = DatasetBuilder().build_from_training_candidate(candidate)
    assert dataset.source_response_ids == ()
    assert dataset.input_text == candidate.input_text

    teacher = TeacherModel(
        id="t1",
        name="Local evaluator",
        provider="calibra",
        capabilities=("belief_extraction",),
    )
    task = TeacherTask(
        id="task1",
        task_type="belief_extraction",
        input_text="summarize learned fact",
        instructions="extract concise belief text",
        expected_format="text",
    )
    council = TeacherCouncil([teacher])
    response = TeacherResponse(
        id="resp1",
        teacher_id="t1",
        task_id="task1",
        output_text="Patch applied and verified.",
        confidence=0.9,
    )
    council.register_response(response)
    assert council.responses_for_task("task1")[0] == response

    packet = GraphContextBuilder(graph).build("Patch")
    assert packet.facts
    assert any("Patch applied" in fact.text for fact in packet.facts)
