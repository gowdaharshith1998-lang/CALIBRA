"""Build a real calibration holdout file for split-conformal gating.

Input:
    benchmarks/locomo/results/raw_calibra.json

Output:
    brain/data/calibration_holdout_v1.jsonl

Correctness label (`is_correct`) is derived from the raw record using the same
heuristic used in earlier LoCoMo diagnostics:
`f1 > 0.3 or em == 1.0 or contains >= 0.5`.

The LoCoMo payload does not expose an explicit calibrated confidence value.
When `confidence` is unavailable, we fall back to a deterministic heuristic
that combines:

- answer contains ratio (`contains`)
- question-length normalization
- answer-length normalization
- normalized F1 score

This is intentionally labeled as a proxy and **not** a true model posterior
probability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


RAW_LOCOMO_PATH = Path("benchmarks/locomo/results/raw_calibra.json")
OUT_HOLDOUT_PATH = Path("brain/data/calibration_holdout_v1.jsonl")


@dataclass(frozen=True)
class HoldoutRow:
    query: str
    confidence: float
    answer: str
    ground_truth: str
    is_correct: bool


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _is_correct(row: dict[str, Any]) -> bool:
    f1 = _to_float(row.get("f1"), default=0.0)
    em = _to_float(row.get("em"), default=0.0)
    contains = _to_float(row.get("contains"), default=0.0)
    return (f1 > 0.3) or (em == 1.0) or (contains >= 0.5)


def _normalized(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


def _hedged(answer: str) -> bool:
    text = (answer or "").strip().lower()
    if not text:
        return True
    phrases = (
        "i don't know",
        "i do not know",
        "not sure",
        "unclear",
        "i'm not sure",
        "i am not sure",
        "can't answer",
        "cannot answer",
        "no idea",
    )
    return any(p in text for p in phrases)


def _fallback_confidence(row: dict[str, Any], stats: dict[str, float]) -> float:
    """Build a proxy confidence value in [0, 1]."""
    contains = _to_float(row.get("contains"), default=0.0)
    f1 = _to_float(row.get("f1"), default=0.0)
    question = str(row.get("question", "")).strip()
    answer = str(row.get("pred", "")).strip()

    question_len = len(question)
    answer_len = len(answer)

    # Proxy intentionally simple and deterministic so it is reproducible in CI.
    qnorm = _normalized(question_len, stats["min_question_len"], stats["max_question_len"])
    anorm = _normalized(answer_len, stats["min_answer_len"], stats["max_answer_len"])
    fnorm = _normalized(f1, stats["min_f1"], stats["max_f1"])

    confidence = 0.35 * contains + 0.25 * qnorm + 0.25 * anorm + 0.15 * fnorm
    if _hedged(answer):
        confidence *= 0.35
    return max(0.0, min(1.0, confidence))


def _build_records(raw_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    question_lens = [len(str(row.get("question", "")).strip()) for row in raw_rows]
    answer_lens = [len(str(row.get("pred", "")).strip()) for row in raw_rows]
    f1_vals = [_to_float(row.get("f1"), default=0.0) for row in raw_rows]

    stats = {
        "min_question_len": float(min(question_lens)) if question_lens else 0.0,
        "max_question_len": float(max(question_lens)) if question_lens else 1.0,
        "min_answer_len": float(min(answer_lens)) if answer_lens else 0.0,
        "max_answer_len": float(max(answer_lens)) if answer_lens else 1.0,
        "min_f1": float(min(f1_vals)) if f1_vals else 0.0,
        "max_f1": float(max(f1_vals)) if f1_vals else 1.0,
    }

    for row in raw_rows:
        question = str(row.get("question", "")).strip()
        pred = str(row.get("pred", "")).strip()
        gold = str(row.get("gold", "")).strip()

        # If raw confidence exists, prefer it; otherwise fallback proxy.
        confidence = row.get("confidence")
        confidence_f = _to_float(confidence, default=-1.0)
        if confidence_f < 0.0:
            confidence_f = _fallback_confidence(row, stats)

        yield HoldoutRow(
            query=question,
            confidence=max(0.0, min(1.0, confidence_f)),
            answer=pred,
            ground_truth=gold,
            is_correct=_is_correct(row),
        ).__dict__


def build_holdout(raw_path: Path = RAW_LOCOMO_PATH, out_path: Path = OUT_HOLDOUT_PATH) -> int:
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    # Expected shape:
    # {"arms": {"calibra-on-claude": {"answers": [...]}}}
    answers = payload["arms"]["calibra-on-claude"]["answers"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for row in _build_records(answers):
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
            count += 1
    return count


def main() -> int:
    count = build_holdout()
    print(f"Wrote {count} calibration rows to {OUT_HOLDOUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

