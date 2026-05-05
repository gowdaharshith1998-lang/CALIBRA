"""KalshiBench runner (Phase 6.6).

Two arms:
  - claude-baseline: ask `claude -p` for P(YES) directly.
  - calibra-on-claude: observe question into a fresh Calibra project brain,
    recall, then ask with recalled context for P(YES).

Hard rule: dispatch concurrency is capped at 5 for this phase.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from benchmarks.kalshi.dataset_loader import DatasetUnavailable, KalshiExample, load_kalshibench
from benchmarks.locomo.calibra_adapter import CalibraAdapter
from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter


_FLOAT_RE = re.compile(r"(-?\d+(?:\.\d+)?)")


async def _ask_with_semaphore(claude: Any, prompt: str, semaphore: asyncio.Semaphore) -> str:
    """Enforce concurrency limit even for naive mocks.

    Production adapter (`ClaudeCodeAdapter`) already accepts a semaphore, but unit
    tests may provide `ask_async(prompt)` without internal throttling.
    """
    async with semaphore:
        if hasattr(claude, "ask_async"):
            try:
                return await claude.ask_async(prompt, semaphore)
            except TypeError:
                return await claude.ask_async(prompt)
        return getattr(claude, "ask")(prompt)


def parse_probability(text: str) -> float:
    """Extract first float and clamp to [0,1]."""
    m = _FLOAT_RE.search(text.strip())
    if not m:
        raise ValueError(f"Could not parse probability from: {text!r}")
    p = float(m.group(1))
    if p < 0.0:
        p = 0.0
    if p > 1.0:
        p = 1.0
    return p


def baseline_prompt(ex: KalshiExample) -> str:
    desc = f"\nDetails: {ex.description}" if ex.description.strip() else ""
    return (
        "You are answering a prediction market question.\n"
        'Output ONLY a single number: the probability (0.0 to 1.0) that the outcome is "YES".\n'
        "No prose, no percent sign.\n\n"
        f"Question: {ex.question}{desc}\n"
        "P(YES):"
    )


def calibra_prompt(context: str, ex: KalshiExample) -> str:
    ctx = f"Recalled beliefs:\n{context}\n\n" if context.strip() else "Recalled beliefs: (none)\n\n"
    desc = f"\nDetails: {ex.description}" if ex.description.strip() else ""
    return (
        f"{ctx}"
        "You are answering a prediction market question.\n"
        'Using ONLY the recalled beliefs above (if any), output ONLY a single number: '
        'the probability (0.0 to 1.0) that the outcome is "YES".\n'
        "No prose, no percent sign.\n\n"
        f"Question: {ex.question}{desc}\n"
        "P(YES):"
    )


@dataclass
class RecordedPrediction:
    arm: str
    example_id: str
    category: str
    question: str
    outcome: int
    probability_yes: float
    used_recall_context: bool
    latency_s: float
    error: Optional[str] = None


async def _run_baseline(
    examples: list[KalshiExample],
    claude: Any,
    semaphore: asyncio.Semaphore,
    on_item: Optional[Callable[[RecordedPrediction], None]] = None,
) -> list[RecordedPrediction]:
    async def one(ex: KalshiExample) -> RecordedPrediction:
        try:
            prompt = baseline_prompt(ex)
            t0 = time.monotonic()
            out = await _ask_with_semaphore(claude, prompt, semaphore)
            lat = time.monotonic() - t0
            p = parse_probability(out)
            rec = RecordedPrediction(
                arm="claude-baseline",
                example_id=ex.id,
                category=ex.category,
                question=ex.question,
                outcome=ex.outcome,
                probability_yes=p,
                used_recall_context=False,
                latency_s=round(lat, 3),
            )
        except Exception as e:
            rec = RecordedPrediction(
                arm="claude-baseline",
                example_id=ex.id,
                category=ex.category,
                question=ex.question,
                outcome=ex.outcome,
                probability_yes=0.5,
                used_recall_context=False,
                latency_s=0.0,
                error=f"{type(e).__name__}: {e}",
            )
        if on_item:
            on_item(rec)
        return rec

    return await asyncio.gather(*[one(ex) for ex in examples])


async def _run_calibra(
    examples: list[KalshiExample],
    claude: Any,
    semaphore: asyncio.Semaphore,
    *,
    recall_limit: int = 5,
    calibra_factory: Optional[Callable[[Path], CalibraAdapter]] = None,
    on_item: Optional[Callable[[RecordedPrediction], None]] = None,
) -> list[RecordedPrediction]:
    calibra_factory = calibra_factory or (lambda p: CalibraAdapter.fresh(p))

    async def one(ex: KalshiExample) -> RecordedPrediction:
        try:
            with tempfile.TemporaryDirectory(prefix="kalshi_calibra_") as td:
                calibra = calibra_factory(Path(td))
                calibra.observe_turn(f"{ex.question}\n\n{ex.description}".strip())
                ctx = calibra.recall_context(ex.question, limit=recall_limit)
                prompt = calibra_prompt(ctx, ex)
                t0 = time.monotonic()
                out = await _ask_with_semaphore(claude, prompt, semaphore)
                lat = time.monotonic() - t0
                p = parse_probability(out)
                rec = RecordedPrediction(
                    arm="calibra-on-claude",
                    example_id=ex.id,
                    category=ex.category,
                    question=ex.question,
                    outcome=ex.outcome,
                    probability_yes=p,
                    used_recall_context=bool(ctx.strip()),
                    latency_s=round(lat, 3),
                )
        except Exception as e:
            rec = RecordedPrediction(
                arm="calibra-on-claude",
                example_id=ex.id,
                category=ex.category,
                question=ex.question,
                outcome=ex.outcome,
                probability_yes=0.5,
                used_recall_context=False,
                latency_s=0.0,
                error=f"{type(e).__name__}: {e}",
            )
        if on_item:
            on_item(rec)
        return rec

    return await asyncio.gather(*[one(ex) for ex in examples])


def write_raw(path: Path, *, arm: str, dataset_repo: str, records: list[RecordedPrediction], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arm": arm,
        "dataset_repo": dataset_repo,
        "n_total": len(records),
        "n_errored": sum(1 for r in records if r.error),
        "records": [asdict(r) for r in records],
        "meta": meta,
        "ran_at": time.time(),
    }
    path.write_text(json.dumps(payload, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["claude-baseline", "calibra-on-claude"])
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--concurrency", type=int, default=5, help="Hard-capped at 5 for Phase 6.6")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefer-repo", type=str, default="kalshi/KalshiBench")
    ap.add_argument("--fallback-repo", type=str, default="2084Collective/kalshibench-v2")
    ap.add_argument("--recall-limit", type=int, default=5)
    return ap


async def _main_async(args: argparse.Namespace) -> int:
    if args.concurrency != 5:
        raise SystemExit("Phase 6.6 hard rule: --concurrency must be exactly 5")

    try:
        examples = load_kalshibench(
            limit=args.limit,
            seed=args.seed,
            prefer_repo=args.prefer_repo,
            fallback_repo=args.fallback_repo,
        )
        dataset_repo = examples[0].source_repo if examples else args.fallback_repo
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
    meta = {"limit": args.limit, "seed": args.seed, "recall_limit": args.recall_limit}

    if args.arm == "claude-baseline":
        recs = await _run_baseline(
            examples,
            claude,
            sem,
            on_item=lambda r: print(
                f"[{r.example_id}] p={r.probability_yes:.2f} y={r.outcome}"
                + (f" ERR={r.error[:60]}" if r.error else ""),
                flush=True,
            ),
        )
    else:
        recs = await _run_calibra(
            examples,
            claude,
            sem,
            recall_limit=args.recall_limit,
            on_item=lambda r: print(
                f"[{r.example_id}] p={r.probability_yes:.2f} y={r.outcome}"
                + (" ctx" if r.used_recall_context else "")
                + (f" ERR={r.error[:60]}" if r.error else ""),
                flush=True,
            ),
        )

    write_raw(args.output, arm=args.arm, dataset_repo=dataset_repo, records=recs, meta=meta)
    return 0


class _AsyncClaudeShim:
    """Tests use synchronous ``.ask`` mocks; production uses ``.ask_async``."""

    def __init__(self, inner: object) -> None:
        self._inner = inner

    async def ask_async(self, prompt: str, semaphore: asyncio.Semaphore) -> str:
        if hasattr(self._inner, "ask_async"):
            return await self._inner.ask_async(prompt, semaphore)
        async with semaphore:
            return getattr(self._inner, "ask")(prompt)


def run_arm(
    arm: str,
    examples: list[KalshiExample],
    claude: object,
    *,
    concurrency: int = 5,
    recall_limit: int = 5,
    calibra_factory: Optional[Callable[[Path], CalibraAdapter]] = None,
) -> list[RecordedPrediction]:
    if concurrency != 5:
        raise ValueError("Phase 6.6 hard rule: concurrency must be 5")
    shim = _AsyncClaudeShim(claude)
    sem = asyncio.Semaphore(concurrency)

    async def _go() -> list[RecordedPrediction]:
        if arm == "claude-baseline":
            return await _run_baseline(examples, shim, sem, on_item=None)
        return await _run_calibra(
            examples,
            shim,
            sem,
            recall_limit=recall_limit,
            calibra_factory=calibra_factory,
            on_item=None,
        )

    return asyncio.run(_go())


def main(argv: Optional[list[str]] = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())

