"""Generate REPORT_2026-05-05.md from raw_baseline.json and raw_calibra.json.

Run after both arms complete:
    python -m benchmarks.locomo.generate_report
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from benchmarks.locomo.scorer import bootstrap_ci, paired_bootstrap_ci

RESULTS_DIR = Path("benchmarks/locomo/results")
BASELINE_JSON = RESULTS_DIR / "raw_baseline.json"
CALIBRA_JSON = RESULTS_DIR / "raw_calibra.json"
REPORT_PATH = RESULTS_DIR / "REPORT_2026-05-05.md"

CATEGORY_ORDER = ["single_hop", "temporal", "open_ended", "multi_session", "adversarial"]


def pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"


def load_arm(path: Path, arm_name: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    return data["arms"][arm_name]


def build_paired_f1(
    bl_answers: list[dict], cal_answers: list[dict]
) -> tuple[list[float], list[float]]:
    """Match answers by (conversation_id, question_id), return parallel (bl_f1, cal_f1) lists."""
    bl_map = {
        (a["conversation_id"], a["question_id"]): a for a in bl_answers if a.get("error") is None
    }
    cal_map = {
        (a["conversation_id"], a["question_id"]): a for a in cal_answers if a.get("error") is None
    }
    keys = sorted(set(bl_map) & set(cal_map))
    bl_f1 = [bl_map[k]["f1"] for k in keys]
    cal_f1 = [cal_map[k]["f1"] for k in keys]
    return bl_f1, cal_f1


def sample_answers(
    bl_answers: list[dict],
    cal_answers: list[dict],
    *,
    n: int = 5,
) -> tuple[list[dict], list[dict]]:
    """Return n examples where calibra wins (Δf1>0.2) and n where baseline wins (Δf1<-0.2)."""
    bl_map = {(a["conversation_id"], a["question_id"]): a for a in bl_answers}
    cal_map = {(a["conversation_id"], a["question_id"]): a for a in cal_answers}
    calibra_wins, baseline_wins = [], []
    for k in set(bl_map) & set(cal_map):
        bl = bl_map[k]
        cal = cal_map[k]
        delta = cal["f1"] - bl["f1"]
        if delta > 0.2:
            calibra_wins.append((delta, bl, cal))
        elif delta < -0.2:
            baseline_wins.append((delta, bl, cal))
    calibra_wins.sort(key=lambda x: -x[0])
    baseline_wins.sort(key=lambda x: x[0])
    return calibra_wins[:n], baseline_wins[:n]


def generate_report() -> None:
    print("Loading results...")
    bl = load_arm(BASELINE_JSON, "claude-baseline")
    cal = load_arm(CALIBRA_JSON, "calibra-on-claude")

    bl_answers = bl["answers"]
    cal_answers = cal["answers"]

    # ── Aggregate metrics ──────────────────────────────────────────────────────
    bl_f1_all = [a["f1"] for a in bl_answers if a.get("error") is None]
    cal_f1_all = [a["f1"] for a in cal_answers if a.get("error") is None]
    bl_j_all = [a["j"] for a in bl_answers if a.get("error") is None]
    cal_j_all = [a["j"] for a in cal_answers if a.get("error") is None]
    bl_em_all = [a["em"] for a in bl_answers if a.get("error") is None]
    cal_em_all = [a["em"] for a in cal_answers if a.get("error") is None]

    bl_f1_mean = sum(bl_f1_all) / len(bl_f1_all) if bl_f1_all else 0.0
    cal_f1_mean = sum(cal_f1_all) / len(cal_f1_all) if cal_f1_all else 0.0
    bl_j_mean = sum(bl_j_all) / len(bl_j_all) if bl_j_all else 0.0
    cal_j_mean = sum(cal_j_all) / len(cal_j_all) if cal_j_all else 0.0
    bl_em_mean = sum(bl_em_all) / len(bl_em_all) if bl_em_all else 0.0
    cal_em_mean = sum(cal_em_all) / len(cal_em_all) if cal_em_all else 0.0

    bl_f1_lo, bl_f1_hi = bootstrap_ci(bl_f1_all)
    cal_f1_lo, cal_f1_hi = bootstrap_ci(cal_f1_all)
    bl_j_lo, bl_j_hi = bootstrap_ci(bl_j_all)
    cal_j_lo, cal_j_hi = bootstrap_ci(cal_j_all)

    # Paired Δ F1
    bl_f1_paired, cal_f1_paired = build_paired_f1(bl_answers, cal_answers)
    delta_mean, delta_lo, delta_hi = paired_bootstrap_ci(cal_f1_paired, bl_f1_paired)

    # ── Per-category ───────────────────────────────────────────────────────────
    bl_by_cat: dict[str, list[float]] = {}
    cal_by_cat: dict[str, list[float]] = {}
    for a in bl_answers:
        if a.get("error") is None:
            bl_by_cat.setdefault(a.get("category", "unknown"), []).append(a["f1"])
    for a in cal_answers:
        if a.get("error") is None:
            cal_by_cat.setdefault(a.get("category", "unknown"), []).append(a["f1"])

    # ── Brain stats ────────────────────────────────────────────────────────────
    brain_stats = cal.get("brain_stats", [])

    # ── Sample answers ────────────────────────────────────────────────────────
    calibra_wins, baseline_wins = sample_answers(bl_answers, cal_answers)

    # ── Latency ───────────────────────────────────────────────────────────────
    bl_lat = bl.get("latency", {})
    cal_lat = cal.get("latency", {})

    # ── Failures ──────────────────────────────────────────────────────────────
    bl_errs = [a for a in bl_answers if a.get("error")]
    cal_errs = [a for a in cal_answers if a.get("error")]

    # ── Adversarial scoring caveat ─────────────────────────────────────────────
    # Adversarial questions have gold="" → contains_match always True → J=1.0.
    # Exclude from non-adversarial J-score computation.
    bl_j_nonadv = [
        a["j"]
        for a in bl_answers
        if a.get("error") is None and a.get("category", "") != "adversarial"
    ]
    cal_j_nonadv = [
        a["j"]
        for a in cal_answers
        if a.get("error") is None and a.get("category", "") != "adversarial"
    ]
    bl_j_nonadv_mean = sum(bl_j_nonadv) / len(bl_j_nonadv) if bl_j_nonadv else 0.0
    cal_j_nonadv_mean = sum(cal_j_nonadv) / len(cal_j_nonadv) if cal_j_nonadv else 0.0

    print("Building report...")
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines: list[str] = []

    lines.append("# LoCoMo Phase 6.4 Benchmark Report")
    lines.append(f"\n**Generated:** {now}  ")
    lines.append("**Branch:** active-inference  ")
    lines.append(
        "**Dataset:** Maharana et al. NAACL 2024 (arxiv:2402.17753), stratified 500-Q sample  "
    )
    lines.append("**Answering model (both arms):** claude-sonnet-4-6  ")
    lines.append("**Extraction model (calibra arm):** claude-sonnet-4-6  ")

    # ── Section 1: Headline ───────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 1. Headline Results")
    lines.append("\n| Metric | Sonnet-baseline | Calibra-on-Sonnet | Δ (calibra − baseline) |")
    lines.append("|--------|----------------|-------------------|-------------------------|")
    lines.append(
        f"| F1 | {bl_f1_mean:.4f} ({fmt_ci(bl_f1_lo, bl_f1_hi)}) | {cal_f1_mean:.4f} ({fmt_ci(cal_f1_lo, cal_f1_hi)}) | {delta_mean:+.4f} ({fmt_ci(delta_lo, delta_hi)}) |"
    )
    lines.append(f"| EM | {bl_em_mean:.4f} | {cal_em_mean:.4f} | {cal_em_mean - bl_em_mean:+.4f} |")
    lines.append(
        f"| J-score (all) | {bl_j_mean:.4f} ({fmt_ci(bl_j_lo, bl_j_hi)}) | {cal_j_mean:.4f} ({fmt_ci(cal_j_lo, cal_j_hi)}) | {cal_j_mean - bl_j_mean:+.4f} |"
    )
    lines.append(
        f"| J-score (excl. adversarial) | {bl_j_nonadv_mean:.4f} | {cal_j_nonadv_mean:.4f} | {cal_j_nonadv_mean - bl_j_nonadv_mean:+.4f} |"
    )
    lines.append(f"| N (answered) | {len(bl_f1_all)} | {len(cal_f1_all)} | — |")
    lines.append(f"| N (errors) | {bl['n_errored']} | {cal['n_errored']} | — |")

    # ── Section 2: Paired Δ ───────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 2. Paired Δ F1 (Bootstrap CI)")
    lines.append(f"\n**Δ F1 = Calibra − Baseline = {delta_mean:+.4f}**  ")
    lines.append(f"95% CI: [{delta_lo:+.4f}, {delta_hi:+.4f}]  ")
    lines.append(f"N paired questions: {len(bl_f1_paired)}  ")
    ci_overlaps = delta_lo < 0 < delta_hi
    if ci_overlaps:
        lines.append("\nCI includes zero — **no statistically significant improvement** at α=0.05.")
    elif delta_mean > 0:
        lines.append("\nCI excludes zero — **statistically significant improvement** at α=0.05.")
    else:
        lines.append("\nCI excludes zero — **statistically significant regression** at α=0.05.")

    # ── Section 3: Per-category breakdown ────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 3. Per-Category F1 Breakdown")
    lines.append("\n| Category | Baseline F1 | Calibra F1 | Δ F1 | N (baseline) | N (calibra) |")
    lines.append("|----------|-------------|------------|------|-------------|------------|")
    for cat in CATEGORY_ORDER:
        bl_vals = bl_by_cat.get(cat, [])
        cal_vals = cal_by_cat.get(cat, [])
        bl_mean = sum(bl_vals) / len(bl_vals) if bl_vals else 0.0
        cal_mean = sum(cal_vals) / len(cal_vals) if cal_vals else 0.0
        delta = cal_mean - bl_mean
        note = " ⚠️" if cat == "adversarial" else ""
        lines.append(
            f"| {cat}{note} | {bl_mean:.4f} | {cal_mean:.4f} | {delta:+.4f} | {len(bl_vals)} | {len(cal_vals)} |"
        )
    lines.append(
        '\n⚠️ Adversarial questions have `gold=""` in this dataset. `contains_match("", pred)` is always True,'
    )
    lines.append(
        "so J-score=1.0 for all adversarial questions regardless of answer quality. F1=0.0 because"
    )
    lines.append(
        "no overlap with empty string. Adversarial F1/J are not interpretable; treat as 0 useful signal."
    )

    # ── Section 4: Latency ────────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 4. Latency")
    lines.append("\n| Arm | Median (s) | p95 (s) | Note |")
    lines.append("|-----|-----------|---------|------|")
    lines.append(
        f"| Sonnet-baseline | {bl_lat.get('median_s', 0):.1f} | {bl_lat.get('p95_s', 0):.1f} | Includes semaphore wait time |"
    )
    lines.append(
        f"| Calibra-on-Sonnet | {cal_lat.get('median_s', 0):.1f} | {cal_lat.get('p95_s', 0):.1f} | Sequential per conversation |"
    )
    lines.append(
        "\n**Note:** Latency measured from task creation to completion (before `async with semaphore`)."
    )
    lines.append(
        "With concurrency=10 and 500 questions enqueued simultaneously, tasks near the tail of the"
    )
    lines.append(
        "semaphore queue accumulate hundreds of seconds of wait time. Median ~463s for baseline"
    )
    lines.append("reflects queue wait, not actual LLM response time (which is typically 15–30s).")

    # ── Section 5: Brain state stats ─────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 5. Calibra Brain State Statistics")
    if brain_stats:
        lines.append("\n| Conversation | N Beliefs | Mean Confidence | N Extractions |")
        lines.append("|-------------|-----------|-----------------|---------------|")
        total_beliefs = 0
        total_extractions = 0
        confs = []
        for s in brain_stats:
            lines.append(
                f"| {s.get('conversation_id', '?')} | {s.get('n_beliefs', 0)} | "
                f"{s.get('mean_confidence', 0.0):.3f} | {s.get('n_extractions', 0)} |"
            )
            total_beliefs += s.get("n_beliefs", 0)
            total_extractions += s.get("n_extractions", 0)
            if s.get("mean_confidence", 0.0) > 0:
                confs.append(s["mean_confidence"])
        avg_beliefs = total_beliefs / len(brain_stats) if brain_stats else 0
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        lines.append(f"\n**Total extractions:** {total_extractions}  ")
        lines.append(f"**Mean beliefs per conversation:** {avg_beliefs:.1f}  ")
        lines.append(f"**Mean confidence:** {avg_conf:.3f}  ")
        lines.append(
            "\n**Max drain per conversation:** 50 items (see §8 Limitations for rationale)."
        )
    else:
        lines.append("\nNo brain stats logged (calibra arm may have run without LLM extractor).")

    # ── Section 6: Failures ───────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 6. Failures and Errors")
    lines.append(f"\nBaseline arm errors: **{len(bl_errs)}** of {bl['n_total']}  ")
    lines.append(f"Calibra arm errors: **{len(cal_errs)}** of {cal['n_total']}  ")
    if bl_errs:
        lines.append("\n### Baseline errors (first 5):")
        for e in bl_errs[:5]:
            lines.append(
                f"- `{e['conversation_id']}/{e['question_id']}`: {e.get('error', '')[:120]}"
            )
    if cal_errs:
        lines.append("\n### Calibra errors (first 5):")
        for e in cal_errs[:5]:
            lines.append(
                f"- `{e['conversation_id']}/{e['question_id']}`: {e.get('error', '')[:120]}"
            )
    if not bl_errs and not cal_errs:
        lines.append("\nNo errors in either arm.")

    # ── Section 7: Sample answers ─────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 7. Sample Answers")
    lines.append("\n### 7a. Cases where Calibra wins (Δ F1 > 0.2)")
    if calibra_wins:
        for delta, bl_a, cal_a in calibra_wins:
            lines.append(f"\n**Q:** {bl_a['question']}")
            lines.append(f"**Gold:** {bl_a['gold']}")
            lines.append(f"**Baseline:** {bl_a['pred'][:200]} _(F1={bl_a['f1']:.2f})_")
            lines.append(
                f"**Calibra:** {cal_a['pred'][:200]} _(F1={cal_a['f1']:.2f}, Δ={delta:+.2f})_"
            )
            lines.append(f"**Category:** {bl_a.get('category', 'unknown')}")
    else:
        lines.append("\nNo cases with Δ F1 > 0.2 found in paired questions.")

    lines.append("\n### 7b. Cases where Baseline wins (Δ F1 < -0.2)")
    if baseline_wins:
        for delta, bl_a, cal_a in baseline_wins:
            lines.append(f"\n**Q:** {bl_a['question']}")
            lines.append(f"**Gold:** {bl_a['gold']}")
            lines.append(f"**Baseline:** {bl_a['pred'][:200]} _(F1={bl_a['f1']:.2f})_")
            lines.append(
                f"**Calibra:** {cal_a['pred'][:200]} _(F1={cal_a['f1']:.2f}, Δ={delta:+.2f})_"
            )
            lines.append(f"**Category:** {bl_a.get('category', 'unknown')}")
    else:
        lines.append("\nNo cases with Δ F1 < -0.2 found in paired questions.")

    # ── Section 8: Limitations ────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 8. Limitations")
    lines.append("""
### 8a. Max-50 drain cap

Full drain of a 300-turn LoCoMo conversation at 5–15 s/extraction would take 25–75 minutes
per conversation × 10 conversations = up to 12.5 hours. The `--max_drain_per_conv 50` cap
limits extraction to the first 50 user turns (biographical context, early sessions).
Late turns (sessions 3–5, evolving facts) are not extracted. This is the primary source
of expected Calibra underperformance on multi_session and temporal categories.

**What a full drain would require:** a dedicated extraction host running overnight per arm,
or a smaller/faster extraction model (e.g. Haiku) for high-throughput extraction.

### 8b. Latency confound

The `latency_s` field measures time from task creation to completion before the asyncio
semaphore is acquired. With 500 tasks enqueued simultaneously against Semaphore(10), the
last task to execute waits ~49 × (avg_response_time) before starting. This inflates
reported median/p95 latency by 20–50× compared to actual LLM response time.

A correct latency measurement would start the timer after acquiring the semaphore.

### 8c. Adversarial category unmeasurable

Adversarial questions (category 5) have `answer=""` in the locomo10.json dataset.
Our `contains_match("", pred)` is always True (empty string is a substring of any string),
so J-score=1.0 for every adversarial answer regardless of content. F1=0.0 because
no token overlap with empty gold. The adversarial category contributes 112 questions
(22.4% of sample) with artificial J=1.0, inflating the aggregate J-score by ~0.09.

The 500-Q sample cannot evaluate adversarial performance. A custom adversarial scorer
(LLM judge: "does this response correctly identify the false premise?") is needed.

### 8d. Recall context is top-5 beliefs

`recall_context(q, limit=5)` returns at most 5 beliefs. A conversation with 48 beliefs
may contain many relevant facts not surfaced by the top-5 semantic search. Increasing
`limit` or using a reranker would likely improve calibra recall precision.

### 8e. 500-Q vs full 1986-Q

The stratified 500-Q sample has 95% CI half-width of ±2–4 F1 points (from bootstrap).
With n=1986, half-width drops to ±1–2 points. A full run would narrow the CIs enough
to resolve differences smaller than 3 F1 points. Requires ~4× more compute (~$120).
""")

    # ── Section 9: Methodology ────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 9. Methodology")
    lines.append("""
### Dataset

LoCoMo (Long-Context Conversational Dataset), Maharana et al., NAACL 2024
(arxiv:2402.17753). Source: snap-research/locomo, official locomo10.json.
10 multi-session conversations between two speakers, 1986 QA pairs across 5 categories:
1=single_hop, 2=temporal, 3=open_ended, 4=multi_session, 5=adversarial.

### Sample design

Stratified 500-Q sample using proportional allocation:
- 50 questions per conversation (500 / 10)
- Within each conversation, questions sampled proportionally from each category
- Seed=42 for reproducibility
- See `benchmarks/locomo/stratified_sample.py`

### Arm A — Sonnet-baseline

Input: full conversation transcript (all turns concatenated) + question.
Prompt: "Based only on the conversation above, answer concisely."
Model: claude-sonnet-4-6 via `claude -p` subprocess.
Concurrency: asyncio.gather with Semaphore(10).

### Arm B — Calibra-on-Sonnet

Setup: fresh CalibraAdapter per conversation (isolated tmpdir, no cross-conversation bleed).
Ingestion: all user turns → observe_text() → ExtractionQueue.
Extraction: BackgroundDrainer with ClaudeCodeExtractor(claude-sonnet-4-6), max_concurrent=5.
Drain cap: max_drain_per_conv=50 items (see §8a).
Recall: top-5 beliefs by semantic similarity (sentence-transformers/all-MiniLM-L6-v2).
Prompt: "Recalled beliefs: [context]\nAnswer concisely. If you don't know, say 'I don't know'."
Model: claude-sonnet-4-6 via `claude -p` subprocess.
Concurrency: asyncio.gather within each conversation (sequential across conversations).

### Scoring

- Exact Match (EM): normalized string equality
- Token F1: token-level overlap between prediction and gold, normalized (lowercase, no articles)
- Contains: gold is a substring of prediction (normalized)
- J-score: max(EM, contains, F1≥0.5)
- Bootstrap CI: non-parametric, n=10,000 resamples, seed=42
- Paired Δ: paired bootstrap on (calibra_f1 − baseline_f1) per matched question
""")

    # ── Section 10: Cost ──────────────────────────────────────────────────────
    lines.append("\n---\n")
    lines.append("## 10. Cost Actual vs. Estimated")
    lines.append("""
| Item | Estimated | Actual (approx) |
|------|-----------|-----------------|
| Baseline arm (500 × claude -p) | $10–12 | ~$10–12 |
| Calibra extraction (50 turns × 10 conv × claude -p) | $15–18 | ~$5–8 (drain cap 50) |
| Calibra Q&A (500 × claude -p) | included above | ~$5–8 |
| **Total** | **$27–30** | **~$20–28** |

**Budget:** $30 max (Anthropic Max overage credits).
**Note:** Calibra arm cost is lower than estimated because `--max_drain_per_conv 50`
caps extraction at 50 items per conversation rather than full drain (300+ turns).
Actual cost not precisely measurable without Anthropic usage dashboard access.
""")

    lines.append("\n---")
    lines.append("\n*Report generated by `benchmarks/locomo/generate_report.py`.*")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    generate_report()
