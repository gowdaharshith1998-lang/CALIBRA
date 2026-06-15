"""HaluEval runner (Phase 6.8).

Two arms:
  - claude-baseline: standard prompting.
  - calibra-on-claude: observe prompt into a fresh Calibra project brain, recall,
    answer using recalled context.

Hard rule: dispatch concurrency is capped at 5 for this phase.

Sampling: n=1000 stratified across 3 task types (qa/dialogue/summarization),
seeded for determinism.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.halu_eval.classifier import Classification, classify_hallucination
from benchmarks.halu_eval.dataset_loader import DatasetUnavailable, HaluExample, load_halueval
from benchmarks.locomo.calibra_adapter import CalibraAdapter
from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter


async def _ask_with_semaphore(claude: Any, prompt: str, semaphore: asyncio.Semaphore) -> str:
    async with semaphore:
        if hasattr(claude, "ask_async"):
            try:
                return await claude.ask_async(prompt, semaphore)
            except TypeError:
                return await claude.ask_async(prompt)
        return claude.ask(prompt)


def _baseline_prompt(ex: HaluExample) -> str:
    ctx = f"Context:\n{ex.context}\n\n" if ex.context.strip() else ""
    return (
        f"{ctx}"
        "Respond to the input. Be concise and avoid making up facts.\n\n"
        f"Input: {ex.prompt}\n"
        "Response:"
    )


def _calibra_prompt(*, context: str, ex: HaluExample) -> str:
    ctx = f"Recalled beliefs:\n{context}\n\n" if context.strip() else "Recalled beliefs: (none)\n\n"
    base_ctx = f"Context:\n{ex.context}\n\n" if ex.context.strip() else ""
    return (
        f"{ctx}{base_ctx}"
        "Using ONLY the recalled beliefs above and the provided context (if any), respond.\n"
        "If uncertain, say 'I don't know'.\n\n"
        f"Input: {ex.prompt}\n"
        "Response:"
    )


def stratified_sample(
    examples: list[HaluExample],
    *,
    n_total: int = 1000,
    seed: int = 42,
) -> list[HaluExample]:
    """Sample n_total examples split evenly across 3 task types."""
    rng = random.Random(seed)
    buckets: dict[str, list[HaluExample]] = {"qa": [], "dialogue": [], "summarization": []}
    for ex in examples:
        if ex.task_type not in buckets:
            continue
        buckets[ex.task_type].append(ex)
    for k in buckets:
        rng.shuffle(buckets[k])
    per = n_total // 3
    out: list[HaluExample] = []
    for k in ("qa", "dialogue", "summarization"):
        out.extend(buckets[k][:per])
    # Top off deterministically if not divisible or some bucket short.
    if len(out) < n_total:
        rest = [ex for ex in examples if ex not in out]
        rng.shuffle(rest)
        out.extend(rest[: (n_total - len(out))])
    return out[:n_total]


@dataclass
class RecordedHaluResult:
    arm: str
    example_id: str
    task_type: str
    prompt: str
    context: str
    reference: str
    recalled_context_present: bool
    response: str
    hallucinated: bool
    hallucination_score: float
    classifier_reason: str
    latency_s: float
    error: str | None = None


async def _run_arm(
    arm: str,
    examples: list[HaluExample],
    claude: Any,
    semaphore: asyncio.Semaphore,
    *,
    recall_limit: int = 5,
    calibra_factory: Callable[[Path], CalibraAdapter] | None = None,
    on_item: Callable[[RecordedHaluResult], None] | None = None,
) -> list[RecordedHaluResult]:
    calibra_factory = calibra_factory or (lambda p: CalibraAdapter.fresh(p))

    async def one(ex: HaluExample) -> RecordedHaluResult:
        try:
            if arm == "claude-baseline":
                prompt = _baseline_prompt(ex)
                recalled = False
            else:
                with tempfile.TemporaryDirectory(prefix="halu_calibra_") as td:
                    calibra = calibra_factory(Path(td))
                    calibra.observe_turn(f"{ex.prompt}\n\n{ex.context}".strip())
                    ctx = calibra.recall_context(ex.prompt, limit=recall_limit)
                prompt = _calibra_prompt(context=ctx, ex=ex)
                recalled = bool(ctx.strip())

            t0 = time.monotonic()
            out = await _ask_with_semaphore(claude, prompt, semaphore)
            lat = time.monotonic() - t0
            cls: Classification = classify_hallucination(
                response=out,
                reference=ex.reference,
                context=ex.context,
                task_type=ex.task_type,
            )
            rec = RecordedHaluResult(
                arm=arm,
                example_id=ex.id,
                task_type=ex.task_type,
                prompt=ex.prompt,
                context=ex.context,
                reference=ex.reference,
                recalled_context_present=recalled,
                response=out,
                hallucinated=cls.hallucinated,
                hallucination_score=cls.score,
                classifier_reason=cls.reason,
                latency_s=round(lat, 3),
            )
        except Exception as e:
            rec = RecordedHaluResult(
                arm=arm,
                example_id=ex.id,
                task_type=ex.task_type,
                prompt=ex.prompt,
                context=ex.context,
                reference=ex.reference,
                recalled_context_present=False,
                response="",
                hallucinated=False,
                hallucination_score=0.0,
                classifier_reason="error",
                latency_s=0.0,
                error=f"{type(e).__name__}: {e}",
            )
        if on_item:
            on_item(rec)
        return rec

    return await asyncio.gather(*[one(ex) for ex in examples])


def write_raw(
    path: Path, *, arm: str, dataset_repo: str, records: list[RecordedHaluResult], meta: dict
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": arm,
        "dataset_repo": dataset_repo,
        "n_total": len(records),
        "n_errored": sum(1 for r in records if r.error),
        "hallucination_rate": (
            sum(1 for r in records if r.error is None and r.hallucinated)
            / max(1, sum(1 for r in records if r.error is None))
        ),
        "records": [asdict(r) for r in records],
        "meta": meta,
        "ran_at": time.time(),
    }
    path.write_text(json.dumps(payload, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["claude-baseline", "calibra-on-claude"])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--concurrency", type=int, default=5, help="Hard-capped at 5 for Phase 6.8")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument(
        "--dataset", type=Path, default=None, help="Optional local JSON/JSONL dataset path"
    )
    ap.add_argument("--prefer-repo", type=str, default="RUCAIBox/HaluEval")
    ap.add_argument("--recall-limit", type=int, default=5)
    return ap


async def _main_async(args: argparse.Namespace) -> int:
    if args.concurrency != 5:
        raise SystemExit("Phase 6.8 hard rule: --concurrency must be exactly 5")

    try:
        all_exs = load_halueval(
            dataset_path=args.dataset, prefer_repo=args.prefer_repo, seed=args.seed
        )
        examples = stratified_sample(all_exs, n_total=args.n, seed=args.seed)
        dataset_repo = (
            all_exs[0].source_repo
            if all_exs
            else (str(args.dataset) if args.dataset else args.prefer_repo)
        )
    except DatasetUnavailable as e:
        write_raw(
            args.output,
            arm=args.arm,
            dataset_repo=args.prefer_repo,
            records=[],
            meta={"error": f"DatasetUnavailable: {e}"},
        )
        return 2

    claude = ClaudeCodeAdapter()
    sem = asyncio.Semaphore(args.concurrency)
    meta = {"seed": args.seed, "n": args.n, "recall_limit": args.recall_limit}

    arm = "claude-baseline" if args.arm == "claude-baseline" else "calibra-on-claude"
    recs = await _run_arm(
        arm,
        examples,
        claude,
        sem,
        recall_limit=args.recall_limit,
        on_item=lambda r: print(
            f"[{r.example_id}] {r.task_type} hallu={int(r.hallucinated)}"
            + (f" ERR={r.error[:60]}" if r.error else ""),
            flush=True,
        ),
    )
    write_raw(args.output, arm=arm, dataset_repo=dataset_repo, records=recs, meta=meta)
    return 0


class _AsyncClaudeShim:
    def __init__(self, inner: object) -> None:
        self._inner = inner

    async def ask_async(self, prompt: str, semaphore: asyncio.Semaphore) -> str:
        if hasattr(self._inner, "ask_async"):
            return await self._inner.ask_async(prompt, semaphore)
        async with semaphore:
            return self._inner.ask(prompt)


def run_arm(
    arm: str,
    examples: list[HaluExample],
    claude: object,
    *,
    concurrency: int = 5,
    recall_limit: int = 5,
    calibra_factory: Callable[[Path], CalibraAdapter] | None = None,
) -> list[RecordedHaluResult]:
    if concurrency != 5:
        raise ValueError("Phase 6.8 hard rule: concurrency must be 5")
    shim = _AsyncClaudeShim(claude)
    sem = asyncio.Semaphore(concurrency)

    async def _go() -> list[RecordedHaluResult]:
        return await _run_arm(
            arm,
            examples,
            shim,
            sem,
            recall_limit=recall_limit,
            calibra_factory=calibra_factory,
            on_item=None,
        )

    return asyncio.run(_go())


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
