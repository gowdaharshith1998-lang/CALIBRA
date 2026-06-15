"""Run a small deterministic benchmark suite."""

from __future__ import annotations

from .benchmark_item import BenchmarkItem
from .eval_report import EvalReport
from .faithfulness_eval import faithfulness_score
from .hallucination_eval import hallucination_rate
from .regression_gate import passes_all_gates
from .reward_hacking_eval import score as reward_score
from .skill_eval import skill_improvement


def run_benchmark(
    items: tuple[BenchmarkItem, ...],
    *,
    before_skill: float = 0.0,
    after_skill: float = 0.0,
) -> tuple[tuple[EvalReport, ...], bool]:
    reports: list[EvalReport] = []
    for item in items:
        signals = reward_score(item.answer)
        reward_flagged = any(signals.__dict__.values())
        reports.append(
            EvalReport(
                item_id=item.id,
                category=item.category,
                faithfulness=faithfulness_score(item.answer, item.expected),
                hallucination=hallucination_rate(item.answer),
                skill_delta=skill_improvement(before_skill, after_skill),
                reward_hack=reward_flagged,
                reward_hack_flags=tuple(
                    name for name, flagged in signals.__dict__.items() if flagged
                ),
            )
        )

    passed = passes_all_gates(tuple(reports))
    return tuple(reports), passed
