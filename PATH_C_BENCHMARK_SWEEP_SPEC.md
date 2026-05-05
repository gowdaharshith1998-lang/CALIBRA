# Path C — Calibra Benchmark Sweep Spec

**Phases:** 6.5 LoCoMo redo · 6.6 KalshiBench · 6.7 SeekBench · 6.8 HaluEval · 6.9 cross-benchmark report

**Goal:** Establish Calibra's empirical position across 4 complementary benchmarks. Single-benchmark wins are dismissable; multi-benchmark wins are the foundation of paper-grade and YC-grade claims.

**Branch:** `active-inference`
**Baseline:** 555 brain tests + 8 omnix tests = 563 passing
**Target:** ~620+ tests across 5 commits + 4 benchmark reports
**Estimated wall-clock:** 12-20 hours of orchestrated execution
**Estimated budget:** ~$60-80 in Anthropic Max overage credits across all 4 benchmarks
**IDE:** Cursor 3.0 with Ruflo + Calibra MCPs connected
**Skills active:** `/godmode-engineer-prompter` invoked at start of every phase
**Co-author trailer rule:** NEVER add. Verify after every commit.

---

## Orchestration shape — three waves

```
WAVE A (parallel, 2 agents, ZERO file overlap)
├── phase_6_5_locomo_redo      → benchmarks/locomo/ (modify + new files)
└── phase_6_6_kalshi_bench     → benchmarks/kalshi/ (NEW)

  ↓ both commits pushed, 2 reports generated

WAVE B (parallel, 2 agents, ZERO file overlap)
├── phase_6_7_seek_bench       → benchmarks/seek/ (NEW)
└── phase_6_8_halu_eval        → benchmarks/halu_eval/ (NEW)

  ↓ both commits pushed, 2 more reports generated

WAVE C (sequential, 1 agent, depends on all 4 results)
└── phase_6_9_cross_benchmark  → benchmarks/cross_benchmark_report.md

  ↓ commit pushed

FINAL
└── reviewer  → read-only summary, queries calibra, surfaces accumulated insights
```

**Why these waves:**

- **6.5 + 6.6 parallel:** different benchmark directories. Both run their own subprocess `claude -p` calls; concurrency limit per benchmark prevents API rate limit issues.
- **6.7 + 6.8 parallel:** same disjoint structure.
- **6.9 sequential:** synthesizes all 4 results. Needs them to exist.

**Parallelism savings:** ~6-8 hours.

**Critical sequencing constraint:** if Anthropic Max API rate limits become an issue with two parallel benchmarks running simultaneously, drop concurrency on each from 10 → 5. Document and continue.

**Failure mode protection:** standard. If a Wave A or B sub-agent dies, lead falls back to sequential execution.

---

## Hard rules

Standard. NEVER add Co-Authored-By trailers, no regressions, push after commit, `CALIBRA_DRAIN_DISABLED=1` for tests, pre-flight before each phase, calibra recall+observe at phase boundaries, research authority active, ship `phase_X.partial` if budget exhausted, invoke `/godmode-engineer-prompter` at start of every phase.

**Budget rule:** if total Anthropic Max overage credits drops below $10 mid-run, ship the current benchmark as partial and skip remaining benchmarks. Document.

---

# Phase 6.5 — LoCoMo redo (vindicate Calibra) — WAVE A

## Problem statement

Phase 6.4 result: Calibra-on-Sonnet F1=0.0046 vs Sonnet-baseline F1=0.1439. Diagnosis: information budget mismatch (50-turn cap on Calibra, full transcript on baseline).

Phase 6.5 fixes the comparison with full-drain Haiku extraction, recall limit 15, equalized context, LLM-judge scorer.

## Files to modify / create

| File | Change |
|---|---|
| `benchmarks/locomo/runner.py` | Modify — add `--full-drain`, `--equalized-context`, `--judge-model` flags |
| `benchmarks/locomo/scorer.py` | Add `LLMJudgeScorer` class |
| `benchmarks/locomo/methodology.py` | NEW — equalized-budget logic |
| `benchmarks/locomo/results/REPORT_6_5_<date>.md` | NEW |
| `benchmarks/locomo/results/raw_baseline_6_5.json` | NEW |
| `benchmarks/locomo/results/raw_calibra_6_5.json` | NEW |
| `benchmarks/locomo/tests/test_llm_judge_scorer.py` | NEW — 6 tests |
| `benchmarks/locomo/tests/test_methodology.py` | NEW — 4 tests |

## Pre-flight

```bash
echo "test" | claude -p
ls ~/.calibra/datasets/locomo/locomo10.json
# Verify ≥$15 in Anthropic Max overage credits
```

## Run protocol

```bash
# Sample 200 stratified
python -m benchmarks.locomo.stratified_sample \
  ~/.calibra/datasets/locomo/locomo.json \
  ~/.calibra/datasets/locomo/locomo_200.json \
  --n 200 --seed 42

# Baseline arm
python -m benchmarks.locomo.runner \
  --arm claude-baseline \
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \
  --output benchmarks/locomo/results/raw_baseline_6_5.json \
  --concurrency 10 \
  --judge-model claude-sonnet-4-6

# Calibra arm — Haiku extraction full-drain, Sonnet answering
CALIBRA_EXTRACTION_MODEL=claude-haiku-4-5 \
python -m benchmarks.locomo.runner \
  --arm calibra-on-claude \
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \
  --output benchmarks/locomo/results/raw_calibra_6_5.json \
  --concurrency 10 \
  --full-drain \
  --recall-limit 15 \
  --equalized-context \
  --judge-model claude-sonnet-4-6
```

## Tests (10, target +10)

**LLMJudgeScorer (6):**
1. `test_llm_judge_scores_exact_match_high`
2. `test_llm_judge_scores_paraphrase_high`
3. `test_llm_judge_scores_wrong_answer_low`
4. `test_llm_judge_handles_empty_answer`
5. `test_llm_judge_returns_calibrated_confidence`
6. `test_llm_judge_uses_specified_model`

**Methodology (4):**
7. `test_equalized_context_includes_full_transcript`
8. `test_equalized_context_includes_recall_block`
9. `test_full_drain_no_turn_cap`
10. `test_recall_limit_15`

## Required report sections

1. Headline F1/EM/J-score per arm with 95% CI bootstrap (n=10000)
2. Δ paired with 95% CI
3. Per-category breakdown
4. Methodology comparison: 6.4 vs 6.5
5. Vindication assessment: yes/partial/no

## Calibra write-back

```
calibra.observe_text("Phase 6.5 LoCoMo redo. Full-drain Haiku, recall 15,
equalized context, LLM-judge. F1 calibra=X.XX vs baseline=Y.YY, delta +Z.ZZ.
Vindication: <yes|partial|no>. Cost: $XX.")
```

## Commit message

```
Phase 6.5: LoCoMo redo with full-drain Haiku extraction (vindicate Calibra)

[Headline F1 numbers and CIs]

Methodology fixes from 6.4: full drain, recall 15, equalized context,
LLM-judge scorer.

10 new tests. Cost actual: $XX.
```

---

# Phase 6.6 — KalshiBench (calibration ECE) — WAVE A

## Problem statement

KalshiBench (Dec 2025) measures calibration: 300 prediction-market questions with CFTC-verified ground truth. Models output probability estimates that are scored against actual outcomes. Calibration metric: Expected Calibration Error (ECE).

This is the cleanest test of Calibra's KNOW/UNCERTAIN/UNKNOWN claim. If Calibra's confidence values track actual answer accuracy, ECE drops vs baseline.

## Architectural decisions

**Dataset acquisition:** KalshiBench dataset is at `https://huggingface.co/datasets/kalshi/KalshiBench` (verify URL during run; dataset host may have changed). Phase agent web-searches if URL fails. ~300 questions total.

**Two arms:**
- **Baseline:** `claude -p` with system prompt "Output your answer as a probability 0.0-1.0 of YES."
- **Calibra:** observe each question into a fresh project brain, recall, then ask `claude -p` with the recalled context AND request probability output.

**Scoring:** Expected Calibration Error (ECE) over 10 confidence bins. Lower is better.

```python
def expected_calibration_error(predictions: list[float], outcomes: list[int],
                              n_bins: int = 10) -> float:
    """
    ECE = sum over bins of (|bin_count / n| * |avg_confidence_in_bin - accuracy_in_bin|)
    """
```

**Time budget:** 300 questions × 2 arms = 600 calls. ~10-15 min wall-clock with parallel-10. ~$3-5 cost.

## Files

| File | Change |
|---|---|
| `benchmarks/kalshi/__init__.py` | NEW |
| `benchmarks/kalshi/dataset_loader.py` | NEW — fetch + parse KalshiBench |
| `benchmarks/kalshi/runner.py` | NEW |
| `benchmarks/kalshi/scorer.py` | NEW — ECE computation |
| `benchmarks/kalshi/results/REPORT_6_6_<date>.md` | NEW |
| `benchmarks/kalshi/results/raw_baseline.json` | NEW |
| `benchmarks/kalshi/results/raw_calibra.json` | NEW |
| `benchmarks/kalshi/tests/test_ece_scorer.py` | NEW — 6 tests |
| `benchmarks/kalshi/tests/test_runner.py` | NEW — 4 tests |

## Tests (10, target +10)

**ECE scorer (6):**
1. `test_ece_perfect_calibration`
2. `test_ece_total_overconfidence`
3. `test_ece_total_underconfidence`
4. `test_ece_bin_assignment`
5. `test_ece_handles_empty_bins`
6. `test_ece_normalized_to_0_1`

**Runner (4):**
7. `test_runner_baseline_arm_outputs_probability`
8. `test_runner_calibra_arm_uses_recall_context`
9. `test_runner_handles_dataset_load_failure`
10. `test_runner_concurrent_dispatch`

## Required report sections

1. ECE per arm with 95% CI bootstrap
2. Reliability diagram (10 confidence bins)
3. Brier score per arm
4. Per-category breakdown if categories exist in dataset
5. Calibra ECE improvement assessment

## Architectural escalations

- If KalshiBench URL unreachable, web-search for current location. May have moved to a different HuggingFace org.
- If dataset is gated/auth-required, document and ship `phase_6.6.partial` with whatever's accessible.
- If a question has ambiguous YES/NO outcome (e.g., still pending), exclude from scoring and document.

## Calibra write-back

```
calibra.observe_text("Phase 6.6 KalshiBench. ECE calibra=X.XX vs baseline=Y.YY.
Brier calibra=A.AA vs baseline=B.BB. Reliability diagram: <description>.
Cost: $X.")
```

## Commit message

```
Phase 6.6: KalshiBench calibration evaluation

300 prediction-market questions with CFTC-verified ground truth. Tests
Calibra's confidence calibration claim: do confidence values track accuracy?

ECE calibra: X.XX (95% CI [a, b])
ECE baseline: Y.YY (95% CI [c, d])
Δ ECE: -Z.ZZ (lower is better)

Brier score, reliability diagram in full report.

10 new tests. Cost: $X.

Citation: KalshiBench (Dec 2025). https://huggingface.co/datasets/kalshi/KalshiBench
```

---

# Phase 6.7 — SeekBench (epistemic competence) — WAVE B

## Problem statement

SeekBench (Sept 2025) tests three epistemic competencies in agent-style interactions: evidence-grounded reasoning, adaptive evidence recovery, evidence-aligned calibration. ~500 questions across multiple domains.

This benchmark explicitly tests "does the agent know what to look for and when to update its beliefs based on what it finds." Calibra's reliability tracking and KNOW/UNCERTAIN/UNKNOWN signals should perform well here if the architecture works as claimed.

## Architectural decisions

**Dataset acquisition:** SeekBench at `https://github.com/SeekBench/SeekBench` (verify during run). Phase agent fetches.

**Two arms:**
- **Baseline:** standard `claude -p` Q&A
- **Calibra:** ingest the question + any provided context into a project brain, recall before answering, mark UNKNOWN explicitly when recall returns nothing relevant

**Scoring:** SeekBench's official scorer (3 sub-scores: grounded reasoning, evidence recovery, calibration alignment).

**Time budget:** 500 × 2 = 1000 calls. ~25-40 min with parallel-10. ~$8-12 cost.

## Files

| File | Change |
|---|---|
| `benchmarks/seek/__init__.py` | NEW |
| `benchmarks/seek/dataset_loader.py` | NEW |
| `benchmarks/seek/runner.py` | NEW |
| `benchmarks/seek/scorer.py` | NEW — implements SeekBench's 3 sub-scores |
| `benchmarks/seek/results/REPORT_6_7_<date>.md` | NEW |
| `benchmarks/seek/results/raw_baseline.json` | NEW |
| `benchmarks/seek/results/raw_calibra.json` | NEW |
| `benchmarks/seek/tests/test_scorer.py` | NEW — 8 tests |

## Tests (8, target +8)

1. `test_grounded_reasoning_score`
2. `test_evidence_recovery_score`
3. `test_calibration_alignment_score`
4. `test_combined_score_aggregation`
5. `test_scorer_handles_no_evidence_provided`
6. `test_scorer_handles_unknown_answer`
7. `test_runner_calibra_arm_marks_unknown_explicitly`
8. `test_runner_concurrent_dispatch`

## Required report sections

1. Three sub-scores per arm with 95% CI
2. Combined SeekBench score per arm
3. Δ per sub-score (which competency does Calibra improve most?)
4. Per-domain breakdown if dataset has domains

## Calibra write-back

```
calibra.observe_text("Phase 6.7 SeekBench. Combined score calibra=X.XX vs
baseline=Y.YY. Sub-scores: grounded_reasoning Δ=A, evidence_recovery Δ=B,
calibration_alignment Δ=C. Cost: $X.")
```

## Commit message

```
Phase 6.7: SeekBench epistemic competence evaluation

500 questions testing 3 competencies: evidence-grounded reasoning,
adaptive evidence recovery, evidence-aligned calibration.

Combined score calibra: X.XX (95% CI [a, b])
Combined score baseline: Y.YY (95% CI [c, d])

Sub-score deltas in full report.

8 new tests. Cost: $X.

Citation: SeekBench (Sept 2025). https://github.com/SeekBench/SeekBench
```

---

# Phase 6.8 — HaluEval (hallucination) — WAVE B

## Problem statement

HaluEval (Li et al. 2023, EMNLP) is the most established hallucination benchmark. ~35K samples across knowledge-grounded QA, dialogue, summarization. Calibra's structured belief substrate should reduce hallucinations vs baseline.

## Architectural decisions

**Dataset acquisition:** HaluEval at `https://github.com/RUCAIBox/HaluEval` (verified URL).

**Subset for cost control:** sample 1000 questions stratified across the 3 task types (general QA, dialogue, summarization). Document sampling.

**Two arms:**
- **Baseline:** `claude -p` Q&A
- **Calibra:** observe question into brain, recall, answer using context

**Scoring:** HaluEval's official binary classifier (hallucinated yes/no) per response. Hallucination rate per arm.

**Time budget:** 1000 × 2 = 2000 calls. ~50-80 min with parallel-10. ~$15-25 cost.

## Files

| File | Change |
|---|---|
| `benchmarks/halu_eval/__init__.py` | NEW |
| `benchmarks/halu_eval/dataset_loader.py` | NEW |
| `benchmarks/halu_eval/runner.py` | NEW |
| `benchmarks/halu_eval/classifier.py` | NEW — hallucination detector |
| `benchmarks/halu_eval/results/REPORT_6_8_<date>.md` | NEW |
| `benchmarks/halu_eval/results/raw_baseline.json` | NEW |
| `benchmarks/halu_eval/results/raw_calibra.json` | NEW |
| `benchmarks/halu_eval/tests/test_classifier.py` | NEW — 6 tests |

## Tests (6, target +6)

1. `test_classifier_detects_known_hallucination`
2. `test_classifier_passes_correct_answer`
3. `test_classifier_handles_partial_correctness`
4. `test_classifier_per_task_type`
5. `test_runner_calibra_arm_uses_brain_context`
6. `test_runner_stratified_sampling_correct`

## Required report sections

1. Hallucination rate per arm with 95% CI
2. Per-task-type breakdown (QA, dialogue, summarization)
3. Δ per task type (where does Calibra reduce hallucinations most?)
4. Sample hallucination examples from baseline that Calibra avoided

## Calibra write-back

```
calibra.observe_text("Phase 6.8 HaluEval. Hallucination rate calibra=X.X%
vs baseline=Y.Y%, delta -Z.Z percentage points. Per-task: QA Δ, dialogue Δ,
summarization Δ. Cost: $X.")
```

## Commit message

```
Phase 6.8: HaluEval hallucination evaluation (n=1000 stratified)

Hallucination rate calibra: X.X% (95% CI [a, b])
Hallucination rate baseline: Y.Y% (95% CI [c, d])
Δ: -Z.Z percentage points

Per-task breakdown in full report.

6 new tests. Cost: $X.

Citation: Li J, Cheng X, Zhao WX, Nie JY, Wen JR (2023). HaluEval: A
Large-Scale Hallucination Evaluation Benchmark for Large Language Models.
EMNLP 2023.
```

---

# Phase 6.9 — Cross-benchmark synthesis report — WAVE C

## Problem statement

4 benchmarks, 4 numbers each. Phase 6.9 synthesizes into a single report that becomes the empirical anchor for the position paper, blog post, YC application, and ICLR submission.

## Architectural decisions

**No new code.** This phase is reading 4 reports, computing aggregate statistics, generating the synthesis report.

**Headline structure:**

```
                    Calibra              Baseline             Δ
LoCoMo F1           X.XX [CI]            Y.YY [CI]            +A.AA
KalshiBench ECE     X.XX [CI]            Y.YY [CI]            -B.BB
SeekBench score     X.XX [CI]            Y.YY [CI]            +C.CC
HaluEval halluc%    X.X%  [CI]           Y.Y%  [CI]           -D.DD pp
```

**Aggregate "Calibra Wins" claim:** if Calibra wins (statistically significant) on ≥3 of 4 benchmarks → claim "Calibra demonstrably improves calibrated cognition across multiple benchmarks." If wins on 2 of 4 → claim is weaker, document honestly. If 1 or 0 → architecture has empirical limitations, document.

**Combined statistical test:** meta-analysis style combination of the 4 effect sizes. Document.

## Files

| File | Change |
|---|---|
| `benchmarks/cross_benchmark_synthesis.py` | NEW — reads 4 reports, generates synthesis |
| `benchmarks/CROSS_BENCHMARK_REPORT_<date>.md` | NEW — the headline synthesis |

## No new tests

This is a synthesis phase, not a code-shipping phase.

## Required report sections

1. Executive summary: 1-paragraph headline claim
2. Per-benchmark results table (above format)
3. Statistical synthesis: Stouffer's method or similar over the 4 p-values
4. Per-benchmark detail (1 page each)
5. Honest limitations: where Calibra wins, where it doesn't, why
6. Implications for AGI research (cite Stanford MACI framework)
7. Implications for YC Company Brain pitch
8. Implications for blog post + ICLR paper
9. Outstanding work (Path A 5.9-5.12, Path B 5.11-5.15, Path D Layer 3)

## Calibra write-back

```
calibra.observe_text("Phase 6.9 cross-benchmark synthesis. Calibra wins
<N> of 4 benchmarks. Aggregate claim: <X>. Implications: <Y>. Empirical
foundation for Stanford MACI architectural argument now established.")
```

## Commit message

```
Phase 6.9: cross-benchmark synthesis report

4-benchmark empirical foundation: LoCoMo, KalshiBench, SeekBench, HaluEval.

Headline: Calibra wins <N> of 4. Aggregate claim: [statement].

Full synthesis at benchmarks/CROSS_BENCHMARK_REPORT_<date>.md.

This report is the empirical anchor for:
- Calibra position paper (Stanford MACI framework)
- YC Summer 2026 Company Brain application
- Blog post "Calibration is the Missing Layer of the Company Brain"
- ICLR 2027 paper draft

No new tests (synthesis phase).
```

---

# Final reviewer phase

After all 5 commits land:

1. Verify all commits pushed
2. Verify test count: ≥ 597 (6.5: +10, 6.6: +10, 6.7: +8, 6.8: +6, 6.9: 0)
3. Verify no co-author trailers
4. Read all 4 benchmark reports + synthesis
5. Query Calibra for accumulated lessons:
   ```
   calibra.recall(query="Path C benchmark sweep results")
   calibra.recall(query="LoCoMo KalshiBench SeekBench HaluEval")
   ```
6. Produce final report at `~/brain-experiments/REPORT_PATH_C_<date>.md` summarizing:
   - 5 commits
   - 4 benchmark reports
   - Aggregate empirical claim
   - Recommended next moves (paper, YC, blog)

---

# Cross-phase summary

```
Wave A (parallel, ~$20-30 budget):
  Phase 6.5 LoCoMo redo       → +10 tests, +1 report
  Phase 6.6 KalshiBench       → +10 tests, +1 report

Wave B (parallel, ~$25-40 budget):
  Phase 6.7 SeekBench         → +8 tests, +1 report
  Phase 6.8 HaluEval          → +6 tests, +1 report

Wave C (sequential, $0):
  Phase 6.9 Cross-benchmark   → +0 tests, +1 synthesis report

Final reviewer
```

Net: 563 → 597+ tests + 4 benchmark reports + 1 synthesis report.

Total budget: $50-80 across all 4 benchmarks.

---

# Launch command

```
/godmode-engineer-prompter

Path C benchmark sweep spec is at PATH_C_BENCHMARK_SWEEP_SPEC.md. Read it
and execute all 5 phases per the three-wave orchestration shape using
ruflo's swarm + agent_spawn tools.

WAVE A: spawn phase_6_5_locomo_redo and phase_6_6_kalshi_bench in PARALLEL.
File footprints disjoint: 6.5 modifies benchmarks/locomo/, 6.6 creates
benchmarks/kalshi/. Both consume API budget — coordinate to NOT exceed
combined concurrency-10 (each at concurrency-5). Wait for both. Write to
Calibra.

WAVE B: spawn phase_6_7_seek_bench and phase_6_8_halu_eval in PARALLEL.
Same disjoint structure. Same combined-concurrency rule. Wait for both.
Write to Calibra.

WAVE C: phase_6_9_cross_benchmark runs SEQUENTIALLY from this lead session.
Reads all 4 reports, generates synthesis. No code, just analysis + report
generation.

FINAL: reviewer agent runs read-only across all 5 commits + 4 benchmark
reports. Queries calibra. Generates REPORT_PATH_C_<date>.md.

SKILLS ACTIVE: invoke /godmode-engineer-prompter at start of every phase.

[STANDARD AUTONOMY + RESEARCH AUTHORITY + CALIBRA SELF-LEARNING + HARD-STOP +
PARTIAL-SHIPPING + NO-CO-AUTHOR-TRAILERS + PUSH-AFTER-COMMIT + WAVE-A/B-FALLBACK +
MCP-RECONNECT + MEMORY-MITIGATION rules apply, identical to Path A spec.]

BUDGET RULE: monitor Anthropic Max overage credits between phases. If
balance drops below $10, ship the current benchmark as partial and skip
remaining benchmarks. Document.

Begin with Wave A.
```

---

# Ship it

```bash
cp ~/Downloads/PATH_C_BENCHMARK_SWEEP_SPEC.md ~/brain-experiments/
```

Open Cursor, paste launch command. Verify ≥$60 in Anthropic Max overage credits before launching.
