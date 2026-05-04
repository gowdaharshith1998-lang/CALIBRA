"""LoCoMo runner — drives the eval loop for both arms.

Two arms:
  - claude-baseline:    prompt = full conversation transcript + question
  - calibra-on-claude:  prompt = recalled beliefs + question

Output is JSON, one record per (conversation, question), plus a final
aggregate block. Resume is supported via the --resume flag: existing
result records are kept and only missing (conv_id, q_id, arm) tuples
are run.
"""

from __future__ import annotations
import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from benchmarks.locomo.calibra_adapter import CalibraAdapter
from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter
from benchmarks.locomo.dataset import (
    LocomoConversation, LocomoQuestion, load_dataset, synthetic_mini,
)
from benchmarks.locomo.scorer import score_answer, aggregate, Score


@dataclass
class RecordedAnswer:
    arm: str
    conversation_id: str
    question_id: str
    question: str
    gold: str
    pred: str
    em: float
    contains: float
    f1: float
    j: float
    error: Optional[str] = None


def baseline_prompt(conv: LocomoConversation, q: LocomoQuestion) -> str:
    transcript = "\n".join(f"{t.role}: {t.text}" for t in conv.turns)
    return (
        f"Conversation:\n{transcript}\n\n"
        f"Based only on the conversation above, answer concisely.\n"
        f"Question: {q.text}\nAnswer:"
    )


def calibra_prompt(context: str, q: LocomoQuestion) -> str:
    if context.strip():
        ctx = f"Recalled beliefs:\n{context}\n\n"
    else:
        ctx = "Recalled beliefs: (none)\n\n"
    return (
        f"{ctx}Based only on the recalled beliefs above, answer concisely. "
        f"If you don't know, say 'I don't know'.\n"
        f"Question: {q.text}\nAnswer:"
    )


def run_arm(
    arm: str,
    conversations: list[LocomoConversation],
    claude: ClaudeCodeAdapter,
    *,
    on_question: Optional[callable] = None,
    skip: Optional[set[tuple[str, str, str]]] = None,
) -> list[RecordedAnswer]:
    skip = skip or set()
    out: list[RecordedAnswer] = []
    with tempfile.TemporaryDirectory(prefix="locomo_calibra_") as td:
        for conv in conversations:
            calibra = None
            if arm == "calibra-on-claude":
                calibra = CalibraAdapter.fresh(Path(td) / conv.conversation_id)
                for t in conv.turns:
                    if t.role == "user":
                        calibra.observe_turn(t.text)
            for q in conv.questions:
                key = (arm, conv.conversation_id, q.id)
                if key in skip:
                    continue
                try:
                    if arm == "claude-baseline":
                        prompt = baseline_prompt(conv, q)
                    else:
                        ctx = calibra.recall_context(q.text, limit=5) if calibra else ""
                        prompt = calibra_prompt(ctx, q)
                    pred = claude.ask(prompt)
                    s: Score = score_answer(pred, q.answer)
                    rec = RecordedAnswer(
                        arm=arm, conversation_id=conv.conversation_id,
                        question_id=q.id, question=q.text, gold=q.answer,
                        pred=pred, em=s.em, contains=s.contains, f1=s.f1, j=s.j,
                    )
                except Exception as e:
                    rec = RecordedAnswer(
                        arm=arm, conversation_id=conv.conversation_id,
                        question_id=q.id, question=q.text, gold=q.answer,
                        pred="", em=0.0, contains=0.0, f1=0.0, j=0.0,
                        error=f"{type(e).__name__}: {e}",
                    )
                out.append(rec)
                if on_question:
                    on_question(rec)
    return out


def write_results(
    path: Path,
    arm: str,
    answers: list[RecordedAnswer],
    *,
    append: bool = False,
) -> dict:
    """Write JSON results to path. Returns the aggregated record."""
    existing: dict = {"arms": {}}
    if append and path.exists():
        with open(path) as f:
            existing = json.load(f)
    scored = [Score(em=a.em, contains=a.contains, f1=a.f1, j=a.j, pred=a.pred, gold=a.gold)
              for a in answers if a.error is None]
    summary = {
        "arm": arm,
        "n_total": len(answers),
        "n_errored": sum(1 for a in answers if a.error),
        "aggregate": aggregate(scored),
        "answers": [asdict(a) for a in answers],
        "ran_at": time.time(),
    }
    arms = existing.setdefault("arms", {})
    arms[arm] = summary
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)
    return summary


def load_skip_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return set()
    skip: set[tuple[str, str, str]] = set()
    for arm, block in data.get("arms", {}).items():
        for a in block.get("answers", []):
            if a.get("error") is None:
                skip.add((arm, a["conversation_id"], a["question_id"]))
    return skip


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["claude-baseline", "calibra-on-claude"])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--append", action="store_true",
                    help="Don't overwrite existing arms in --output")
    ap.add_argument("--resume", action="store_true",
                    help="Skip questions already present in --output")
    ap.add_argument("--dataset", type=Path, default=None,
                    help="Path to a LoCoMo JSON file (overrides default discovery)")
    ap.add_argument("--synthetic", action="store_true",
                    help="Use the built-in 3-conv synthetic mini-dataset")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit to first N conversations (for smoke runs)")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    if args.synthetic:
        convs = synthetic_mini()
    else:
        convs = load_dataset(args.dataset)
    if args.limit:
        convs = convs[: args.limit]

    skip = load_skip_keys(args.output) if args.resume else set()
    claude = ClaudeCodeAdapter()

    answers = run_arm(args.arm, convs, claude, skip=skip)
    summary = write_results(args.output, args.arm, answers, append=args.append)
    print(json.dumps({"arm": args.arm,
                       "n_total": summary["n_total"],
                       "n_errored": summary["n_errored"],
                       "aggregate": summary["aggregate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
