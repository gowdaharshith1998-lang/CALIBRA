"""LoCoMo runner — drives the eval loop for both arms.

Two arms:
  - claude-baseline:    prompt = full conversation transcript + question
  - calibra-on-claude:  prompt = recalled beliefs + question (drain ENABLED)

Output is JSON, one record per (conversation, question), plus a final
aggregate block. Resume is supported via the --resume flag: existing
result records are kept and only missing (conv_id, q_id, arm) tuples
are run.

Concurrency: asyncio.gather + Semaphore(--concurrency, default 10).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmarks.locomo.calibra_adapter import CalibraAdapter
from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter
from benchmarks.locomo.dataset import (
    LocomoConversation,
    LocomoQuestion,
    load_dataset,
    synthetic_mini,
)
from benchmarks.locomo.methodology import equalized_calibra_prompt
from benchmarks.locomo.scorer import (
    LLMJudgeScorer,
    Score,
    aggregate,
    score_with_optional_llm_judge,
)

# LoCoMo category label map (numeric codes → names from Maharana et al. 2024)
CATEGORY_NAMES = {
    "1": "single_hop",
    "2": "temporal",
    "3": "open_ended",
    "4": "multi_session",
    "5": "adversarial",
    "unknown": "unknown",
}
MAX_DRAIN_PER_CONV: int | None = None


def _cat_name(raw: str) -> str:
    return CATEGORY_NAMES.get(str(raw), f"cat_{raw}")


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
    category: str = "unknown"
    latency_s: float = 0.0
    error: str | None = None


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


# ─────────────────────────────────────────────────────────────────────────────
# Async arm runners
# ─────────────────────────────────────────────────────────────────────────────


async def _run_baseline_arm(
    conversations: list[LocomoConversation],
    claude: ClaudeCodeAdapter,
    semaphore: asyncio.Semaphore,
    skip: set,
    on_question: callable | None,
    llm_judge: LLMJudgeScorer | None = None,
) -> list[RecordedAnswer]:
    """All questions across all conversations in parallel."""

    async def process_one(conv: LocomoConversation, q: LocomoQuestion) -> RecordedAnswer:
        key = ("claude-baseline", conv.conversation_id, q.id)
        if key in skip:
            return None  # type: ignore[return-value]
        try:
            prompt = baseline_prompt(conv, q)
            t0 = time.monotonic()
            pred = await claude.ask_async(prompt, semaphore)
            latency = time.monotonic() - t0
            s: Score = score_with_optional_llm_judge(pred, q.answer, llm_judge=llm_judge)
            rec = RecordedAnswer(
                arm="claude-baseline",
                conversation_id=conv.conversation_id,
                question_id=q.id,
                question=q.text,
                gold=q.answer,
                pred=pred,
                em=s.em,
                contains=s.contains,
                f1=s.f1,
                j=s.j,
                category=_cat_name(q.category),
                latency_s=round(latency, 3),
            )
        except Exception as e:
            rec = RecordedAnswer(
                arm="claude-baseline",
                conversation_id=conv.conversation_id,
                question_id=q.id,
                question=q.text,
                gold=q.answer,
                pred="",
                em=0.0,
                contains=0.0,
                f1=0.0,
                j=0.0,
                category=_cat_name(q.category),
                error=f"{type(e).__name__}: {e}",
            )
        if on_question:
            on_question(rec)
        return rec

    tasks = [process_one(conv, q) for conv in conversations for q in conv.questions]
    results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


async def _run_calibra_arm(
    conversations: list[LocomoConversation],
    claude: ClaudeCodeAdapter,
    semaphore: asyncio.Semaphore,
    skip: set,
    on_question: callable | None,
    max_drain_per_conv: int | None = MAX_DRAIN_PER_CONV,
    recall_limit: int = 15,
    equalized_context: bool = False,
    llm_judge: LLMJudgeScorer | None = None,
) -> tuple[list[RecordedAnswer], list[dict]]:
    """Sequential conversations, parallel questions within each.

    Returns (answers, brain_stats_per_conv).
    """
    extraction_model = os.environ.get("CALIBRA_EXTRACTION_MODEL", "claude-sonnet-4-6")
    out: list[RecordedAnswer] = []
    brain_stats_log: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="locomo_calibra_") as td:
        for conv in conversations:
            from brain.extraction.llm_adapters import ClaudeCodeExtractor

            extractor = ClaudeCodeExtractor(
                model_flag=extraction_model,
                timeout_seconds=90.0,
                max_retries=1,
            )
            calibra = CalibraAdapter.fresh(
                Path(td) / conv.conversation_id,
                llm_extractor=extractor,
            )

            # Ingest all user turns
            for t in conv.turns:
                if t.role == "user":
                    calibra.observe_turn(t.text)

            # Drain — blocking, synchronous (Sonnet extraction per turn)
            drain_cap = max_drain_per_conv
            n_queued = calibra.tools.queue.depth()
            cap_s = "unlimited" if drain_cap is None else str(drain_cap)
            print(
                f"  [{conv.conversation_id}] draining up to {cap_s} of {n_queued} queued items ...",
                flush=True,
            )
            loop = asyncio.get_event_loop()
            n_extracted = await loop.run_in_executor(
                None,
                lambda c=calibra, d=drain_cap: c.drain_and_wait(
                    max_wait_s=900.0,
                    max_items=d,
                ),
            )
            stats = calibra.brain_stats()
            stats["conversation_id"] = conv.conversation_id
            stats["n_turns"] = len(conv.turns)
            brain_stats_log.append(stats)
            print(
                f"  [{conv.conversation_id}] drained {n_extracted} items → "
                f"{stats['n_beliefs']} beliefs",
                flush=True,
            )

            # Answer questions in parallel within this conversation
            async def process_one(
                q: LocomoQuestion,
                calibra_ref: CalibraAdapter = calibra,
                conv_ref: LocomoConversation = conv,
            ) -> RecordedAnswer:
                key = ("calibra-on-claude", conv_ref.conversation_id, q.id)
                if key in skip:
                    return None  # type: ignore[return-value]
                try:
                    ctx = calibra_ref.recall_context(q.text, limit=recall_limit)
                    if equalized_context:
                        prompt = equalized_calibra_prompt(conv_ref, ctx, q)
                    else:
                        prompt = calibra_prompt(ctx, q)
                    t0 = time.monotonic()
                    pred = await claude.ask_async(prompt, semaphore)
                    latency = time.monotonic() - t0
                    s: Score = score_with_optional_llm_judge(pred, q.answer, llm_judge=llm_judge)
                    rec = RecordedAnswer(
                        arm="calibra-on-claude",
                        conversation_id=conv_ref.conversation_id,
                        question_id=q.id,
                        question=q.text,
                        gold=q.answer,
                        pred=pred,
                        em=s.em,
                        contains=s.contains,
                        f1=s.f1,
                        j=s.j,
                        category=_cat_name(q.category),
                        latency_s=round(latency, 3),
                    )
                except Exception as e:
                    rec = RecordedAnswer(
                        arm="calibra-on-claude",
                        conversation_id=conv_ref.conversation_id,
                        question_id=q.id,
                        question=q.text,
                        gold=q.answer,
                        pred="",
                        em=0.0,
                        contains=0.0,
                        f1=0.0,
                        j=0.0,
                        category=_cat_name(q.category),
                        error=f"{type(e).__name__}: {e}",
                    )
                if on_question:
                    on_question(rec)
                return rec

            conv_results = await asyncio.gather(*[process_one(q) for q in conv.questions])
            out.extend(r for r in conv_results if r is not None)

    return out, brain_stats_log


# ─────────────────────────────────────────────────────────────────────────────
# Sync helpers (write/load results)
# ─────────────────────────────────────────────────────────────────────────────


def write_results(
    path: Path,
    arm: str,
    answers: list[RecordedAnswer],
    *,
    append: bool = False,
    brain_stats: list[dict] | None = None,
) -> dict:
    existing: dict = {"arms": {}}
    if append and path.exists():
        with open(path) as f:
            existing = json.load(f)
    scored = [
        Score(em=a.em, contains=a.contains, f1=a.f1, j=a.j, pred=a.pred, gold=a.gold)
        for a in answers
        if a.error is None
    ]

    # Per-category breakdown
    by_cat: dict[str, list[Score]] = {}
    for a in answers:
        if a.error is None:
            by_cat.setdefault(a.category, []).append(
                Score(em=a.em, contains=a.contains, f1=a.f1, j=a.j, pred=a.pred, gold=a.gold)
            )
    cat_aggregates = {cat: aggregate(ss) for cat, ss in by_cat.items()}

    # Latency stats
    latencies = [a.latency_s for a in answers if a.error is None and a.latency_s > 0]
    latencies_sorted = sorted(latencies)
    n_lat = len(latencies_sorted)
    median_lat = latencies_sorted[n_lat // 2] if n_lat else 0.0
    p95_lat = latencies_sorted[int(0.95 * n_lat)] if n_lat else 0.0

    summary = {
        "arm": arm,
        "n_total": len(answers),
        "n_errored": sum(1 for a in answers if a.error),
        "aggregate": aggregate(scored),
        "per_category": cat_aggregates,
        "latency": {"median_s": median_lat, "p95_s": p95_lat},
        "answers": [asdict(a) for a in answers],
        "ran_at": time.time(),
    }
    if brain_stats:
        summary["brain_stats"] = brain_stats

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


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["claude-baseline", "calibra-on-claude"])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument(
        "--append", action="store_true", help="Don't overwrite existing arms in --output"
    )
    ap.add_argument(
        "--resume", action="store_true", help="Skip questions already present in --output"
    )
    ap.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to a LoCoMo JSON file (overrides default discovery)",
    )
    ap.add_argument(
        "--synthetic", action="store_true", help="Use the built-in 3-conv synthetic mini-dataset"
    )
    ap.add_argument(
        "--limit", type=int, default=None, help="Limit to first N conversations (for smoke runs)"
    )
    ap.add_argument(
        "--concurrency", type=int, default=10, help="Max concurrent claude -p calls (default 10)"
    )
    ap.add_argument(
        "--max_drain_per_conv",
        type=int,
        default=None,
        help=(
            "[legacy] max user turns to extract per conversation; "
            "set this if --drain-cap is not provided."
        ),
    )
    ap.add_argument(
        "--drain-cap",
        type=int,
        default=MAX_DRAIN_PER_CONV,
        help=("Max user turns to extract per conversation. Default is unlimited (None)."),
    )
    ap.add_argument(
        "--full-drain",
        action="store_true",
        help="Phase 6.5: drain entire extraction queue per conversation (no turn cap).",
    )
    ap.add_argument(
        "--recall-limit",
        type=int,
        default=15,
        help="Top-K beliefs passed to the answering model (default 15).",
    )
    ap.add_argument(
        "--equalized-context",
        action="store_true",
        help="Phase 6.5: include full transcript PLUS recalled beliefs in the prompt.",
    )
    ap.add_argument(
        "--judge-model",
        type=str,
        default="claude-sonnet-4-6",
        help="Model flag for LLM-as-judge scoring (via claude -p --model).",
    )
    ap.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="Disable Sonnet judge; use token-F1 / substring heuristics only.",
    )
    return ap


async def _main_async(args: argparse.Namespace) -> int:
    if args.synthetic:
        convs = synthetic_mini()
    else:
        convs = load_dataset(args.dataset)
    if args.limit:
        convs = convs[: args.limit]

    skip = load_skip_keys(args.output) if args.resume else set()
    claude = ClaudeCodeAdapter()
    semaphore = asyncio.Semaphore(args.concurrency)

    llm_judge: LLMJudgeScorer | None = None
    if not args.no_llm_judge:
        judge_adapt = ClaudeCodeAdapter(model_flag=args.judge_model)
        llm_judge = LLMJudgeScorer(judge_adapt)

    if args.full_drain:
        max_drain: int | None = None
    elif args.drain_cap is not None:
        max_drain = args.drain_cap
    elif args.max_drain_per_conv is not None:
        max_drain = args.max_drain_per_conv
    else:
        max_drain = MAX_DRAIN_PER_CONV

    n_q = sum(len(c.questions) for c in convs)
    print(
        f"Running arm={args.arm} on {len(convs)} conversations, "
        f"{n_q} questions, concurrency={args.concurrency}",
        flush=True,
    )
    t0_wall = time.monotonic()

    brain_stats = None
    if args.arm == "claude-baseline":
        answers = await _run_baseline_arm(
            convs,
            claude,
            semaphore,
            skip,
            on_question=lambda r: print(
                f"  [{r.conversation_id}] {r.question_id} "
                f"f1={r.f1:.2f} cat={r.category}" + (f" ERR={r.error[:40]}" if r.error else ""),
                flush=True,
            ),
            llm_judge=llm_judge,
        )
    else:
        answers, brain_stats = await _run_calibra_arm(
            convs,
            claude,
            semaphore,
            skip,
            on_question=lambda r: print(
                f"  [{r.conversation_id}] {r.question_id} "
                f"f1={r.f1:.2f} cat={r.category}" + (f" ERR={r.error[:40]}" if r.error else ""),
                flush=True,
            ),
            max_drain_per_conv=max_drain,
            recall_limit=args.recall_limit,
            equalized_context=args.equalized_context,
            llm_judge=llm_judge,
        )

    wall_s = time.monotonic() - t0_wall
    summary = write_results(
        args.output,
        args.arm,
        answers,
        append=args.append,
        brain_stats=brain_stats,
    )
    print(
        json.dumps(
            {
                "arm": args.arm,
                "n_total": summary["n_total"],
                "n_errored": summary["n_errored"],
                "aggregate": summary["aggregate"],
                "per_category": summary.get("per_category", {}),
                "latency": summary.get("latency", {}),
                "wall_minutes": round(wall_s / 60, 1),
            },
            indent=2,
        )
    )
    return 0


class _AsyncClaudeShim:
    """Tests use synchronous ``.ask`` mocks; production uses ``.ask_async``."""

    def __init__(self, inner: object) -> None:
        self._inner = inner

    async def ask_async(self, prompt: str, semaphore: asyncio.Semaphore) -> str:
        if hasattr(self._inner, "ask_async"):
            return await self._inner.ask_async(prompt, semaphore)
        async with semaphore:
            ask = self._inner.ask
            return ask(prompt)


def run_arm(
    arm: str,
    conversations: list[LocomoConversation],
    claude: object,
    skip: set | None = None,
    *,
    max_drain_per_conv: int | None = MAX_DRAIN_PER_CONV,
    recall_limit: int = 15,
    equalized_context: bool = False,
    llm_judge: LLMJudgeScorer | None = None,
) -> list[RecordedAnswer]:
    """Synchronous wrapper for unit tests (Phase 6.x harness)."""
    skip = skip or set()
    shim = _AsyncClaudeShim(claude)
    sem = asyncio.Semaphore(10)

    async def _go() -> list[RecordedAnswer]:
        if arm == "claude-baseline":
            return await _run_baseline_arm(
                conversations,
                shim,
                sem,
                skip,
                on_question=None,
                llm_judge=llm_judge,
            )
        out, _ = await _run_calibra_arm(
            conversations,
            shim,
            sem,
            skip,
            on_question=None,
            max_drain_per_conv=max_drain_per_conv,
            recall_limit=recall_limit,
            equalized_context=equalized_context,
            llm_judge=llm_judge,
        )
        return out

    return asyncio.run(_go())


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
