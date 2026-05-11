from __future__ import annotations

from brain.autonomy import IntegratedAutonomyRuntime, PolicyGate, ToolRegistry
from brain.benchmark_gate import BenchmarkCase, BenchmarkGateRunner, GatePolicy, evaluate_gate
from brain.connectors import LocalCalibraSession
from brain.cortex import CalibraRuntime
from brain.datasets import CalibraDatasetExample, JsonlDatasetExporter
from brain.evolution_arena import EvolutionArena
from brain.graph_memory import InMemoryGraphMemory
from brain.homeostasis import StabilityMonitor
from brain.skills import Skill


def test_autonomy_evolution_wave_integration(tmp_path):
    graph = InMemoryGraphMemory()
    session = LocalCalibraSession(CalibraRuntime(graph=graph))
    session.remember_text("debug failures should be reproduced with a focused test")
    skill = Skill(
        id="skill-debug",
        name="Debug Skill",
        description="debug failing tests",
        triggers=("debug", "test"),
        procedure=("reproduce failure",),
        validators=("focused tests pass",),
        stage="verified",
        risk="low",
        reliability=0.9,
    )

    integrated = IntegratedAutonomyRuntime(session).plan_with_memory(
        "debug test failure", skills=[skill]
    )
    assert integrated.recommended_mode == "skill_plan"

    decisions = [
        PolicyGate(ToolRegistry.with_defaults()).evaluate(action.intent)
        for action in integrated.mission_result.mission.planned_actions
    ]
    assert all(not decision.blocked for decision in decisions)

    report = StabilityMonitor().inspect(graph, skills=[skill])
    assert report.signals

    arena = EvolutionArena()
    candidates = arena.propose_skill_variants(skill)
    results = arena.evaluate(candidates)
    winner = arena.select(results)
    assert winner is not None

    gate_results = BenchmarkGateRunner().run(
        [
            BenchmarkCase(
                id="case-1",
                task_type="planner_policy",
                input_text="debug",
                expected_terms=("debug", "context"),
            )
        ],
        {"case-1": "debug context planned"},
    )
    gate = evaluate_gate(gate_results, GatePolicy(min_pass_rate=1.0))
    assert gate.accepted is True

    dataset_path = tmp_path / "calibra.jsonl"
    manifest = JsonlDatasetExporter().export(
        [
            CalibraDatasetExample(
                id="example-1",
                example_type="skill_generation",
                input_text="debug test failure",
                target_text="use focused tests and context planning",
                quality_score=0.9,
            )
        ],
        dataset_path,
    )

    assert manifest.example_count == 1
    assert dataset_path.exists()
