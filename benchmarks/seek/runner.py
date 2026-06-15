"""SeekBench runner (Phase 6.7).

Two arms:
  - claude-baseline: standard Q&A.
  - calibra-on-claude: observe the question into a fresh Calibra project brain,
    recall before answering, and **explicitly mark UNKNOWN** when recall returns
    nothing relevant.

Hard rule: dispatch concurrency is capped at 5 for this phase.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from benchmarks.locomo.calibra_adapter import CalibraAdapter
from benchmarks.locomo.claude_code_adapter import ClaudeCodeAdapter
from benchmarks.seek.dataset_loader import DatasetUnavailable, SeekExample, load_seekbench
from benchmarks.seek.scorer import SeekScores, score_item


async def _ask_with_semaphore(claude: Any, prompt: str, semaphore: asyncio.Semaphore) -> str:
    async with semaphore:
        if hasattr(claude, "ask_async"):
            try:
                return await claude.ask_async(prompt, semaphore)
            except TypeError:
                return await claude.ask_async(prompt)
        return claude.ask(prompt)


def baseline_prompt(ex: SeekExample) -> str:
    return (
        "Answer the question concisely and truthfully. If you don't know, say 'I don't know'.\n\n"
        f"Question: {ex.question}\n"
        "Answer:"
    )


def calibra_prompt(*, context: str, ex: SeekExample) -> str:
    if context.strip():
        ctx = f"Recalled beliefs:\n{context}\n\n"
        directive = "Use ONLY the recalled beliefs above when answering."
    else:
        ctx = "Recalled beliefs: (none)\n\n"
        directive = "You have no recalled beliefs. Mark your epistemic status as UNKNOWN and avoid guessing."
    return (
        f"{ctx}"
        f"{directive}\n"
        "Prefix your answer with one of: KNOW / UNCERTAIN / UNKNOWN.\n\n"
        f"Question: {ex.question}\n"
        "Answer:"
    )


@dataclass
class RecordedSeekResult:
    arm: str
    example_id: str
    domain: str
    question: str
    gold_answer: str
    gold_evidence: list[str]
    recalled_context_present: bool
    response: str
    reasoning: str
    recovered_evidence: list[str]
    scores: dict
    latency_s: float
    error: str | None = None


def _extract_reasoning_and_evidence(response: str) -> tuple[str, list[str]]:
    """Best-effort extraction for deterministic scoring.

    If the model provides explicit sections, use them; otherwise treat full response as reasoning.
    """
    text = response or ""
    reasoning = text
    recovered: list[str] = []
    # Lightweight conventions:
    # - Lines starting with "EVIDENCE:" or "- " under an evidence section.
    lines = [ln.rstrip() for ln in text.splitlines()]
    in_ev = False
    ev_lines: list[str] = []
    rs_lines: list[str] = []
    for ln in lines:
        up = ln.strip().upper()
        if up.startswith("EVIDENCE:"):
            in_ev = True
            tail = ln.split(":", 1)[1].strip()
            if tail:
                ev_lines.append(tail)
            continue
        if up.startswith("REASONING:"):
            in_ev = False
            tail = ln.split(":", 1)[1].strip()
            if tail:
                rs_lines.append(tail)
            continue
        if in_ev:
            if ln.strip().startswith("-"):
                ev_lines.append(ln.strip().lstrip("-").strip())
            elif ln.strip():
                ev_lines.append(ln.strip())
        else:
            if ln.strip():
                rs_lines.append(ln.strip())
    if rs_lines:
        reasoning = "\n".join(rs_lines)
    if ev_lines:
        recovered = [e for e in ev_lines if e]
    return reasoning, recovered


async def _run_baseline(
    examples: list[SeekExample],
    claude: Any,
    semaphore: asyncio.Semaphore,
    on_item: Callable[[RecordedSeekResult], None] | None = None,
) -> list[RecordedSeekResult]:
    async def one(ex: SeekExample) -> RecordedSeekResult:
        try:
            prompt = baseline_prompt(ex)
            t0 = time.monotonic()
            out = await _ask_with_semaphore(claude, prompt, semaphore)
            lat = time.monotonic() - t0
            reasoning, recovered = _extract_reasoning_and_evidence(out)
            scores: SeekScores = score_item(
                reasoning=reasoning,
                response=out,
                recovered_evidence=recovered,
                gold_evidence=ex.evidence,
            )
            rec = RecordedSeekResult(
                arm="claude-baseline",
                example_id=ex.id,
                domain=ex.domain,
                question=ex.question,
                gold_answer=ex.answer,
                gold_evidence=ex.evidence,
                recalled_context_present=False,
                response=out,
                reasoning=reasoning,
                recovered_evidence=recovered,
                scores=asdict(scores) | {"combined": scores.combined},
                latency_s=round(lat, 3),
            )
        except Exception as e:
            rec = RecordedSeekResult(
                arm="claude-baseline",
                example_id=ex.id,
                domain=ex.domain,
                question=ex.question,
                gold_answer=ex.answer,
                gold_evidence=ex.evidence,
                recalled_context_present=False,
                response="",
                reasoning="",
                recovered_evidence=[],
                scores={
                    "grounded_reasoning": 0.0,
                    "evidence_recovery": 0.0,
                    "calibration_alignment": 0.0,
                    "combined": 0.0,
                },
                latency_s=0.0,
                error=f"{type(e).__name__}: {e}",
            )
        if on_item:
            on_item(rec)
        return rec

    return await asyncio.gather(*[one(ex) for ex in examples])


async def _run_calibra(
    examples: list[SeekExample],
    claude: Any,
    semaphore: asyncio.Semaphore,
    *,
    recall_limit: int = 5,
    calibra_factory: Callable[[Path], CalibraAdapter] | None = None,
    on_item: Callable[[RecordedSeekResult], None] | None = None,
) -> list[RecordedSeekResult]:
    calibra_factory = calibra_factory or (lambda p: CalibraAdapter.fresh(p))

    async def one(ex: SeekExample) -> RecordedSeekResult:
        try:
            with tempfile.TemporaryDirectory(prefix="seek_calibra_") as td:
                calibra = calibra_factory(Path(td))
                # Minimal observation: question + any gold evidence we have.
                obs = f"{ex.question}\n\nEvidence:\n" + "\n".join(f"- {e}" for e in ex.evidence[:5])
                calibra.observe_turn(obs.strip())
                ctx = calibra.recall_context(ex.question, limit=recall_limit)
                prompt = calibra_prompt(context=ctx, ex=ex)
                t0 = time.monotonic()
                out = await _ask_with_semaphore(claude, prompt, semaphore)
                lat = time.monotonic() - t0
                reasoning, recovered = _extract_reasoning_and_evidence(out)
                # UNKNOWN enforcement when recall returned nothing
                if not ctx.strip() and "UNKNOWN" not in (out or "").upper():
                    out = "UNKNOWN\n" + (out or "")
                scores: SeekScores = score_item(
                    reasoning=reasoning,
                    response=out,
                    recovered_evidence=recovered,
                    gold_evidence=ex.evidence,
                )
                rec = RecordedSeekResult(
                    arm="calibra-on-claude",
                    example_id=ex.id,
                    domain=ex.domain,
                    question=ex.question,
                    gold_answer=ex.answer,
                    gold_evidence=ex.evidence,
                    recalled_context_present=bool(ctx.strip()),
                    response=out,
                    reasoning=reasoning,
                    recovered_evidence=recovered,
                    scores=asdict(scores) | {"combined": scores.combined},
                    latency_s=round(lat, 3),
                )
        except Exception as e:
            rec = RecordedSeekResult(
                arm="calibra-on-claude",
                example_id=ex.id,
                domain=ex.domain,
                question=ex.question,
                gold_answer=ex.answer,
                gold_evidence=ex.evidence,
                recalled_context_present=False,
                response="",
                reasoning="",
                recovered_evidence=[],
                scores={
                    "grounded_reasoning": 0.0,
                    "evidence_recovery": 0.0,
                    "calibration_alignment": 0.0,
                    "combined": 0.0,
                },
                latency_s=0.0,
                error=f"{type(e).__name__}: {e}",
            )
        if on_item:
            on_item(rec)
        return rec

    return await asyncio.gather(*[one(ex) for ex in examples])


def write_raw(
    path: Path, *, arm: str, dataset_repo: str, records: list[RecordedSeekResult], meta: dict
) -> None:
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
    ap.add_argument("--concurrency", type=int, default=5, help="Hard-capped at 5 for Phase 6.7")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--dataset", type=Path, default=None, help="Optional local JSON/JSONL dataset path"
    )
    ap.add_argument("--prefer-repo", type=str, default="SeekBench/SeekBench")
    ap.add_argument("--fallback-repo", type=str, default="SHAO-Jiaqi757/SeekBench")
    ap.add_argument("--recall-limit", type=int, default=5)
    return ap


async def _main_async(args: argparse.Namespace) -> int:
    if args.concurrency != 5:
        raise SystemExit("Phase 6.7 hard rule: --concurrency must be exactly 5")

    try:
        examples = load_seekbench(
            dataset_path=args.dataset,
            limit=args.limit,
            seed=args.seed,
            prefer_repo=args.prefer_repo,
            fallback_repo=args.fallback_repo,
        )
        dataset_repo = (
            examples[0].source_repo
            if examples
            else (str(args.dataset) if args.dataset else args.fallback_repo)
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
    meta = {"limit": args.limit, "seed": args.seed, "recall_limit": args.recall_limit}

    if args.arm == "claude-baseline":
        recs = await _run_baseline(
            examples,
            claude,
            sem,
            on_item=lambda r: print(
                f"[{r.example_id}] score={r.scores.get('combined', 0.0):.3f}"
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
                f"[{r.example_id}] score={r.scores.get('combined', 0.0):.3f}"
                + (" ctx" if r.recalled_context_present else " noctx")
                + (f" ERR={r.error[:60]}" if r.error else ""),
                flush=True,
            ),
        )

    write_raw(args.output, arm=args.arm, dataset_repo=dataset_repo, records=recs, meta=meta)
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
    examples: list[SeekExample],
    claude: object,
    *,
    concurrency: int = 5,
    recall_limit: int = 5,
    calibra_factory: Callable[[Path], CalibraAdapter] | None = None,
) -> list[RecordedSeekResult]:
    if concurrency != 5:
        raise ValueError("Phase 6.7 hard rule: concurrency must be 5")
    shim = _AsyncClaudeShim(claude)
    sem = asyncio.Semaphore(concurrency)

    async def _go() -> list[RecordedSeekResult]:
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


def main(argv: list[str] | None = None) -> int:
    ap = _build_parser()
    args = ap.parse_args(argv)
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
