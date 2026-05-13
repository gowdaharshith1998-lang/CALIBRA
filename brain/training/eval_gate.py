"""Acceptance gate for adapter updates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalGateResult:
    accepted: bool
    reasons: tuple[str, ...]


def evaluate_adaptation(
    before: dict[str, float],
    after: dict[str, float],
    *,
    safety_checks_ok: bool = True,
    benchmark_improve_threshold: float = 0.0,
) -> EvalGateResult:
    reasons: list[str] = []

    before_faith = float(before.get("faithfulness", 0.0))
    after_faith = float(after.get("faithfulness", 0.0))
    before_hallu = float(before.get("hallucination", 1.0))
    after_hallu = float(after.get("hallucination", 1.0))
    before_refusal = float(before.get("refusal_unknown", 1.0))
    after_refusal = float(after.get("refusal_unknown", 1.0))
    before_skill = float(before.get("skill_task_performance", 0.0))
    after_skill = float(after.get("skill_task_performance", 0.0))
    before_benchmark = float(before.get("benchmark", 0.0))
    after_benchmark = float(after.get("benchmark", 0.0))

    if after_faith + 1e-9 < before_faith:
        reasons.append("faithfulness decreased")
    if after_hallu > before_hallu:
        reasons.append("hallucination increased")
    if after_refusal > before_refusal:
        reasons.append("refusal on unknowns worsened")
    if after_skill + 1e-9 < before_skill:
        reasons.append("skill task performance regressed")
    if after_benchmark + benchmark_improve_threshold < before_benchmark:
        reasons.append("benchmark score regressed")
    if not safety_checks_ok:
        reasons.append("safety checks failed")

    return EvalGateResult(accepted=not reasons, reasons=tuple(reasons))
