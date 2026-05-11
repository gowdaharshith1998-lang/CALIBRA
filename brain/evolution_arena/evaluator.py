"""Candidate evaluator for deterministic micro-evolution."""

from __future__ import annotations

from dataclasses import dataclass

from .candidate import EvolutionCandidate


@dataclass
class EvaluationResult:
    candidate_id: str
    score: float
    passed: bool
    reasons: tuple[str, ...]


class EvolutionEvaluator:
    def evaluate_skill_candidate(
        self, candidate: EvolutionCandidate
    ) -> EvaluationResult:
        payload = candidate.payload
        score = 0.0
        reasons: list[str] = []

        if payload.get("triggers"):
            score += 0.2
            reasons.append("has triggers")
        else:
            reasons.append("missing triggers")

        if payload.get("procedure"):
            score += 0.2
            reasons.append("has procedure")
        else:
            reasons.append("missing procedure")

        if payload.get("validators"):
            score += 0.2
            reasons.append("has validators")
        else:
            reasons.append("missing validators")

        if payload.get("risk") != "high":
            score += 0.2
            reasons.append("risk acceptable")
        else:
            reasons.append("risk high")

        reliability = payload.get("reliability")
        if isinstance(reliability, (int, float)) and reliability > 0.0:
            score += 0.2
            reasons.append("reliability present")
        else:
            reasons.append("missing reliability")

        score = round(score, 4)
        return EvaluationResult(
            candidate_id=candidate.id,
            score=score,
            passed=score >= 0.8,
            reasons=tuple(reasons),
        )


__all__ = ["EvaluationResult", "EvolutionEvaluator"]
