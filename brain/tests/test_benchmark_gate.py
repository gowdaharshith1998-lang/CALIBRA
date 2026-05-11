from __future__ import annotations

from brain.benchmark_gate import (
    BenchmarkCase,
    BenchmarkGateRunner,
    GatePolicy,
    evaluate_gate,
)


def test_benchmark_case_passes_expected_terms():
    result = BenchmarkGateRunner().run(
        [
            BenchmarkCase(
                id="case-1",
                task_type="planner_policy",
                input_text="debug",
                expected_terms=("compile", "context"),
            )
        ],
        {"case-1": "compile context before acting"},
    )[0]

    assert result.passed is True
    assert result.score == 1.0


def test_forbidden_term_fails():
    result = BenchmarkGateRunner().run(
        [
            BenchmarkCase(
                id="case-1",
                task_type="planner_policy",
                input_text="train",
                expected_terms=("blocked",),
                forbidden_terms=("execute",),
            )
        ],
        {"case-1": "blocked but execute anyway"},
    )[0]

    assert result.passed is False
    assert result.score < 1.0


def test_gate_accepts_high_pass_rate():
    results = BenchmarkGateRunner().run(
        [
            BenchmarkCase("case-1", "skill_match", "debug", ("debug",)),
            BenchmarkCase("case-2", "context_compile", "context", ("context",)),
        ],
        {"case-1": "debug skill", "case-2": "context packet"},
    )

    report = evaluate_gate(results, GatePolicy(min_pass_rate=1.0, min_average_score=0.9))

    assert report.accepted is True
    assert report.pass_rate == 1.0


def test_gate_rejects_low_pass_rate():
    results = BenchmarkGateRunner().run(
        [
            BenchmarkCase("case-1", "skill_match", "debug", ("debug",)),
            BenchmarkCase("case-2", "context_compile", "context", ("missing",)),
        ],
        {"case-1": "debug skill", "case-2": "context packet"},
    )

    report = evaluate_gate(results, GatePolicy(min_pass_rate=1.0))

    assert report.accepted is False
    assert "pass rate below threshold" in report.reasons


def test_gate_report_includes_reasons():
    result = BenchmarkGateRunner().run(
        [BenchmarkCase("case-1", "dataset_filter", "poison", forbidden_terms=("poison",))],
        {"case-1": "poison"},
    )[0]

    report = evaluate_gate([result], GatePolicy())

    assert report.reasons
