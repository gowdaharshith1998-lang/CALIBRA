# Phase 6.4 — Defensible LoCoMo Run

**Goal:** produce paper-grade headline number for "Calibra Layer 1 vs claude-baseline" on LoCoMo with confidence intervals and per-category breakdown.

**Branch:** `active-inference`
**Baseline (after Phase 6.3.partial):** 555 brain tests + 8 omnix tests = 563 passing, commit `1e9cbaa` on origin
**Target:** one new commit `Phase 6.4: defensible LoCoMo benchmark` with full report
**Estimated wall-clock:** ~35-45 minutes
**Estimated budget:** ~$27-30 of Anthropic Max overage credits
**Co-author trailer rule:** NEVER add. Verify after commit.

---

## Pre-flight (gating)

```bash
cd ~/brain-experiments
git branch --show-current             # → active-inference
git status --short                    # → clean except Ruflo runtime
git log --oneline -3                  # → 1e9cbaa Phase 6.3.partial at HEAD
pytest brain/tests/ -q                # → 555 passing, 0 failing

# Verify dataset still present from Phase 6.3
ls -la ~/.calibra/datasets/locomo/locomo10.json
ls -la ~/.calibra/datasets/locomo/locomo.json

# Verify claude -p still works
echo "test" | claude -p
```

Confirm Anthropic Max has ≥$30 of overage credits available before starting. If not, halt and report.

---

## Methodology

### Sample design — stratified 500-Q

Take 500 questions from the full 1986, stratified across:
- All 10 conversations (50 questions per conversation)
- All 5 LoCoMo question categories (single-hop, multi-hop, temporal, open-domain, adversarial)

Use proportional allocation within each conversation: if conversation X has 30% temporal questions in the source, it should have ~30% temporal questions in the sample.

If a category is unrepresented in some conversations, sample what exists; document any imbalances in the report.

### Patch `convert_locomo10.py` to preserve categories

The current converter drops `qa[i].category`. Patch:

```python
# In convert_locomo10.py, when emitting each question:
out_q = {
    "question": q["question"],
    "answer": q["answer"],
    "evidence": q.get("evidence", ""),
    "category": q.get("category", "unknown"),  # PRESERVE
}
```

Re-convert and save: `~/.calibra/datasets/locomo/locomo.json` (full) and `~/.calibra/datasets/locomo/locomo_500.json` (stratified subset).

### Models

- **Answering (both arms):** Claude Sonnet 4.6 (`claude-sonnet-4-6`) at default `medium` effort.
- **Extraction (calibra arm only):** Claude Sonnet 4.6 via `ClaudeCodeExtractor`. Set `CALIBRA_EXTRACTION_MODEL=claude-sonnet-4-6` in env. Drop `CALIBRA_DRAIN_DISABLED=1` — drain is ENABLED for this run.

This is the Sonnet-on-Sonnet headline run. No Haiku anywhere.

### Concurrency

Both arms use `asyncio.gather` with `Semaphore(10)` — up to 10 concurrent `claude -p` calls in flight at any moment.

If rate-limit errors appear (HTTP 429), back off to `Semaphore(5)` and retry the failed call with exponential backoff (already in `claude_code_adapter.py` from Phase 6.1). If errors persist with 5 in flight, drop to `Semaphore(2)` and document in report.

### Per-arm protocol

**Arm A — `claude-baseline`:**
- Input: full conversation transcript + question
- Action: single `claude -p` call → answer
- Score: F1, EM, contains, J-score against gold answer

**Arm B — `calibra-on-claude`:**
- Setup: fresh `CalibraAdapter` per conversation (no cross-conversation contamination)
- Ingestion: every user turn → `observe_text(turn)`. Drainer enabled, full Sonnet extraction runs in background.
- Wait for drain to complete after final turn (block until queue is empty for that conversation).
- Per question: `recall(question, limit=5)` → format context block → `claude -p` with context-augmented prompt → answer
- Score: F1, EM, contains, J-score against gold answer

If recall returns 0 beliefs, the prompt instructs Claude to answer "I don't know" — but with full Sonnet extraction running, this should be rare (unlike Phase 6.3.partial where it happened on every question).

### Statistics

- **Per-question scores:** stored in `raw_baseline.json` and `raw_calibra.json`.
- **Aggregate scores per arm:** mean F1, EM, J-score over 500 questions.
- **Bootstrap confidence intervals:** paired bootstrap with n=10,000 resamples.
  Add `scorer.bootstrap_ci(per_q_scores, n=10000, alpha=0.05)` returning `(lower, upper)`.
- **Paired delta:** `Δ = calibra_score - baseline_score` per question. Report mean Δ with 95% CI.
- **Per-category breakdown:** F1 broken out by single-hop, multi-hop, temporal, open-domain, adversarial. Report Δ per category.

### Latency

Track per-call wall time. Report median and p95 per arm.

### Calibra brain state

For each conversation, log:
- `n_beliefs` after ingestion
- `mean_confidence` across beliefs
- `n_extractions` (count of triples extracted)

These go into the report, not committed as raw output.

---

## Files to create or modify

| File | Action |
|---|---|
| `benchmarks/locomo/convert_locomo10.py` | Patch to preserve `category` field |
| `benchmarks/locomo/stratified_sample.py` | NEW — `sample_500(full, seed=42) -> list[dict]` stratified by conversation × category |
| `benchmarks/locomo/scorer.py` | Add `bootstrap_ci(scores, n=10000, alpha=0.05)` |
| `benchmarks/locomo/runner.py` | Add `--concurrency` flag (default 10), wire `asyncio.gather` with `Semaphore`, support per-category breakdown in output |
| `benchmarks/locomo/results/raw_baseline.json` | NEW — 500-Q baseline outputs (replaces 30-Q from 6.3.partial) |
| `benchmarks/locomo/results/raw_calibra.json` | NEW — 500-Q calibra outputs |
| `benchmarks/locomo/results/REPORT_2026-05-05.md` | NEW — full results document |
| `LAB_NOTEBOOK.md` | Append headline number |

---

## Run command

After all patches in place:

```bash
cd ~/brain-experiments

# Sample 500 stratified questions
python -m benchmarks.locomo.stratified_sample \
  ~/.calibra/datasets/locomo/locomo.json \
  ~/.calibra/datasets/locomo/locomo_500.json \
  --n 500 --seed 42

# Baseline arm — full Sonnet
CALIBRA_EXTRACTION_MODEL=claude-sonnet-4-6 \
python -m benchmarks.locomo.runner \
  --arm claude-baseline \
  --dataset ~/.calibra/datasets/locomo/locomo_500.json \
  --output benchmarks/locomo/results/raw_baseline.json \
  --concurrency 10

# Calibra arm — full Sonnet, drain ENABLED
CALIBRA_EXTRACTION_MODEL=claude-sonnet-4-6 \
python -m benchmarks.locomo.runner \
  --arm calibra-on-claude \
  --dataset ~/.calibra/datasets/locomo/locomo_500.json \
  --output benchmarks/locomo/results/raw_calibra.json \
  --concurrency 10
```

If a run crashes mid-flight, the runner supports `--resume` flag. Use `--append --resume` to pick up where it left off.

---

## Required outputs in the report

`benchmarks/locomo/results/REPORT_2026-05-05.md` MUST contain:

1. **Headline:** F1, EM, J-score per arm with 95% CI bootstrap.
2. **Paired Δ:** mean F1 Δ with 95% CI from paired bootstrap.
3. **Per-category breakdown:** F1 per arm × per category × Δ.
4. **Per-conversation latency:** median, p95.
5. **Calibra brain state stats:** n_beliefs distribution, mean confidence distribution.
6. **Failures:** count of conversations that errored out, reasons.
7. **Sample answers:** 5 examples where calibra wins, 5 where baseline wins, with reasoning.
8. **Limitations:** what 500-Q can't tell us, what would need 1986-Q.
9. **Methodology section:** dataset, sample design, scoring, statistical approach.
10. **Cost actual vs estimated.**

---

## Architectural escalations to surface

- **If concurrency-10 hits rate limits:** back off to 5, then 2. Document the rate limit ceiling in the report — this is useful info for future runs.
- **If extraction overwhelms memory:** Calibra arm spins up brain per conversation, drains in background. With Sonnet extraction running on long LoCoMo conversations, RAM could spike. Watch `free -h` in background. If under 1GB free, the runner should pause and resume. Add a memory check guard if not present.
- **If a conversation errors out catastrophically:** ship the run with that conversation's questions excluded, document in report. Don't halt the entire run.
- **If $30 budget exhausts before completion:** ship `phase_6.4.partial` with whatever questions completed. Document remaining budget needed for completion.

---

## Hard rules

1. **NEVER add Co-Authored-By trailers.** Verify:
   ```bash
   git log -1 --pretty=full | grep -i "co-author" || echo "OK no trailer"
   ```
2. **Push after commit.** Don't accumulate locally.
3. **Best-judgment under autonomy.** Make the call, document in commit, move on. Hard-stop ONLY for things that would invalidate prior phases or fundamentally change Calibra.
4. **Research authority active.** If something is broken or unclear, web-search 2025-2026 papers / docs, time-box at 30 min per stuck point, cite in commit.
5. **Calibra self-learning.** Open with `calibra.recall("LoCoMo benchmark methodology")`, close with `calibra.observe_text("Phase 6.4 completed: F1 baseline X.XX, F1 calibra Y.YY, delta +Z.ZZ, key methodology decisions: ...")`.

---

## Commit message template

```
Phase 6.4: defensible LoCoMo benchmark — Calibra-on-Sonnet vs Sonnet-baseline (n=500)

Headline:
  Calibra-on-Sonnet:    F1=X.XX (95% CI [a.aa, b.bb]), J-score=...
  Sonnet-baseline:      F1=Y.YY (95% CI [c.cc, d.dd]), J-score=...
  Δ F1 (paired):        +Z.ZZ (95% CI [e.ee, f.ff], p<0.0X)

Per-category Δ F1:
  single-hop:    +X.XX
  multi-hop:     +X.XX
  temporal:      +X.XX
  open-domain:   +X.XX
  adversarial:   +X.XX

Methodology: 500 questions stratified across 10 conversations × 5 categories
from Maharana et al. NAACL 2024 (arxiv:2402.17753, official locomo10.json
from snap-research/locomo). Two arms run sequentially with concurrency=10.
Both arms answer with claude-sonnet-4-6 at default effort. Calibra arm
extraction with claude-sonnet-4-6, drain enabled.

Bootstrap CI: paired bootstrap n=10,000.

Cost actual: $XX.XX (budget: $30).
Wall-clock: NN minutes.

Full report: benchmarks/locomo/results/REPORT_2026-05-05.md
```

---

## What this run unlocks

If Calibra wins by ≥3 F1 points with non-overlapping CIs:
- YC Summer 2026 application can lead with the number
- Blog post "Calibration is the missing layer of the Company Brain" gets its proof
- ICLR submission has its empirical anchor
- AXIOM landing page can claim "demonstrated improvement on LoCoMo"

If Calibra ties baseline (within CI overlap):
- Architecture works but doesn't show clear advantage on LoCoMo
- Need to investigate: is the recall context too small? Is extraction missing key fact types? Is LoCoMo the wrong benchmark?
- Phase 6.5 — methodological iteration

If Calibra loses:
- Document honestly. This is the most important case to report cleanly.
- Investigate root cause before more building. Could be extraction quality, recall ranking, prompt formatting, or a fundamental architectural issue.

All three outcomes are publishable. Negative results matter too. Honest reporting is the rule.

---

## Launch command (paste into fresh Claude Code session)

```
ultrathink

Phase 6.4 spec is at PHASES_6_4_SPEC.md. Read it and execute.

Pre-flight first:
- Confirm at branch active-inference, working tree clean except Ruflo runtime
- Confirm 555 brain + 8 omnix tests still passing
- Confirm dataset present at ~/.calibra/datasets/locomo/locomo10.json
- Confirm `claude -p` still works
- Confirm Anthropic Max has ≥$30 overage credits

Then implement per spec:
1. Patch convert_locomo10.py to preserve category
2. Re-convert dataset with categories
3. Write benchmarks/locomo/stratified_sample.py
4. Sample 500 stratified questions
5. Add bootstrap_ci to scorer.py
6. Add --concurrency flag and asyncio.gather to runner.py
7. Run baseline arm (~$10-12, ~15 min)
8. Run calibra arm (~$15-18, ~25 min) — drain ENABLED, full Sonnet extraction
9. Generate REPORT_2026-05-05.md with all 10 required sections
10. Append headline to LAB_NOTEBOOK.md
11. Commit Phase 6.4
12. Push
13. Calibra observe_text the lessons learned

Full autonomy authorized. Make decisions and ship results.

RESEARCH AUTHORITY: web-search 2025-2026 papers/docs when stuck, 30 min time-box,
cite in commit.

CALIBRA SELF-LEARNING: open with calibra.recall, close with observe_text.

Hard-stop only for things that would invalidate prior phases or fundamentally
change Calibra's architecture.

If $30 budget exhausts mid-run, ship phase_6.4.partial with whatever completed
and document.

CRITICAL: NEVER add Co-Authored-By trailers. Verify after commit.

Push after commit.

Begin.
```

---

# Ship it

Drop this spec at `~/brain-experiments/PHASES_6_4_SPEC.md` and launch tomorrow morning.
