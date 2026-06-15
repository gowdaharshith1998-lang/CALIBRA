# OMNIX Brain Experiments — Lab Notebook

## Date: April 26, 2026
## Hardware: Lenovo Yoga 7 2-in-1, Ryzen AI 5, 14GB RAM, Fedora
## Model: SmolLM2-360M-Instruct (361,821,120 params)

## Experiment 1: Layer skipping (FAILED — useful failure)

**Hypothesis:** Layers 4-29 contribute <2% delta to residual norm. Maybe skip them.

**Result:** Catastrophic. Skipping middle layers produces gibberish.

| Config | Layers | Output |
|---|---|---|
| Baseline | 32 | Coherent English |
| Skip 13-26 | 18 | Word salad |
| Skip 8-26 | 13 | Gibberish |
| Skip 4-29 | 6 | Random tokens |

**Lesson:** Each layer's small delta matters cumulatively. Cannot remove layers.

---

## Experiment 2: Within-layer sparsity (PROMISING)

**Hypothesis:** Brain fires ~2% of neurons. Maybe each layer can keep top-k% activations.

**Result:** Sweet spot found at 30-50% sparse. Model still works.

**Surprise finding:** At 50% sparse, the dense baseline's refusal template was replaced by direct correct answer ("The capital of France is Paris."). Sparsity selectively damaged instruction-tuning while preserving factual recall.

---

## Experiment 3: Sparsity battery (REAL FINDING)

**Hypothesis:** Test sparsity sensitivity across cognitive task types.

**Result:** Different cognitive functions have different sparsity tolerances.

| Capability | Breaks at sparsity |
|---|---|
| Factual recall | 90%+ |
| Code generation | 70-90% |
| Reasoning | 50-70% |
| Math computation | 50% |
| Refusal/identity | 30-50% |

**Key insight:** Knowledge is stored densely and redundantly. Computation requires active capacity. Instruction-tuning is fragile.

**Implication for brain-inspired AI:**
A small model has more capability than it can express simultaneously.
The bottleneck is computational capacity, not storage.
Adaptive sparsity (right neurons active for each task) could match much larger models on retrieval and language while preserving compute budget for reasoning.

---

## Next experiment: adaptive sparsity by task signal

Hypothesis: detect task type from prompt, apply task-appropriate sparsity level.
Facts: 90% sparse OK. Math: keep dense. Reasoning: 30% sparse max.

---

## Experiment 4: Adaptive sparsity routing (REAL RESULT)

**Date:** April 26, 2026
**Hypothesis:** Detect task type from prompt, apply task-appropriate sparsity. Should beat uniform sparsity.

**Result:** ADAPTIVE matched DENSE baseline. Uniform 50% lost 2 points.

| Mode | Correct | Avg compute | Speed advantage |
|---|---|---|---|
| DENSE baseline | 8/10 | 100% | 1.00x |
| UNIFORM 50% sparse | 6/10 | 50% | ~2x faster but 25% less correct |
| ADAPTIVE routing | 8/10 | 57% | 1.75x faster, same correctness as dense |

**Where uniform 50% failed but adaptive succeeded:**
- MATH-easy (17+25): uniform refused, adaptive answered 42
- MATH-medium (8x12): uniform refused, adaptive answered 96
- LANG-easy (translate): uniform said "¡Hola!" instead of "Buenos días", adaptive got it

**Surprise finding:** On REASON-medium (penguin syllogism), uniform 50% sparse gave the *more logically correct* answer than dense baseline. The dense model has memorized "penguins are unusual" which overrides the syllogism. Sparsity damages this prior, so logic wins. **In some cases, sparsity makes models MORE rational by removing memorized exceptions.**

**Router used:**
- math (numbers + operators) -> 80% kept
- reasoning (if/all/how) -> 70% kept
- code (Python/function) -> 50% kept
- language (translate) -> 40% kept
- fact (what/who/when) -> 30% kept
- default -> 70% kept

**Implication for brain-inspired architecture:**
Brain routing principle works empirically.
A 360M model + smart routing matches dense 360M at 57% compute.
A learned router would likely do better.
This is organ #1 (sparsity routing) of the multi-organ brain architecture.

**Next:** Hopfield working memory module (organ #2).

---

## Experiment 5: Calibra — Bayesian belief network as LLM gate (REAL RESULT)

**Date:** April 30, 2026
**Hypothesis:** A Bayesian active-inference belief network in front of an LLM can prevent hallucinations and inject ground-truth facts the LLM never trained on.

**System built (six weeks, 18 commits on `active-inference` branch):**
- Path A: calibration core. Beliefs as Gaussians or Dirichlets, evidence updates, calibrated_query returning KNOW / UNCERTAIN / UNKNOWN. 60-case benchmark, tuned thresholds, 100% accuracy.
- Phase 3a: LocalLLMClient wrapping Phi-4-mini-instruct (3.8B, MIT license).
- Phase 3b.1: BeliefRetriever — sentence-transformer semantic search mapping free-form questions to beliefs.
- Phase 3b.2: GatedGenerator — routes LLM responses through calibrated_query. KNOW path injects belief value as ground truth. UNCERTAIN path instructs hedging. UNKNOWN path refuses without invoking the LLM.
- Phase 3b.3: build_test_network — 30 hand-authored beliefs across user / project / company domains, distribution 12 KNOW / 6 UNCERTAIN / 12 UNKNOWN.
- Phase 3c: hallucination benchmark, 30 questions, judged by keyword rubric.

**Result:**

| System | Overall | KNOW | UNCERTAIN | UNKNOWN | Wall time |
|---|---|---|---|---|---|
| Bare Phi-4 | 12/30 (40%) | 0/12 | 0/6 | 12/12 | 310s |
| Phi-4 + Calibra | 29/30 (97%) | 12/12 | 5/6 | 12/12 | 94s |

50-point overall accuracy gap. 3.3x speedup (Calibra refuses UNKNOWN cases without invoking the LLM).

**Surprise finding:** The hallucination-prevention thesis didn't get tested as designed. Both systems scored 12/12 on UNKNOWN. Phi-4-mini-instruct, prompted with "if you don't know, say so", refuses honestly on this fixture — the LLM never tried to hallucinate. The architectural anti-hallucination filter Calibra provides was a no-op in this benchmark.

**Where Calibra actually wins is knowledge injection.** Facts that exist only inside the belief network are unavailable to bare Phi-4 — it has no way to know a fictional user is 30 or that a fictional project team has 7 people. On those KNOW questions, bare Phi-4 correctly refuses (rubric scores wrong because we wanted the value), while Calibra supplies the value to the LLM as ground truth in the system prompt. The 50-point gap is real, but the mechanism is "LLM doesn't have access to private structured state without us giving it" — not "LLM hallucinates and we catch it".

**Single Calibra failure (company_annual_revenue):** precision artifact. _weak_gaussian uses precision=0.5 so posterior mu lands at 84.97 instead of 85.0. Calibra reported "around 84.97 million USD" with full hedging — substantively correct, but rubric was looking for "85" as substring. Documented, not fixed: tuning the helper to land exactly at 85 would push the belief into KNOW instead of UNCERTAIN, defeating the purpose.

**Implication for the broader project:**

The thesis Calibra was built to demonstrate (architectural anti-hallucination via Bayesian calibration) is not what this benchmark proves. A v2 fixture with adversarial questions — ones designed to have a strong LLM prior toward fabrication — would actually exercise the filter. That's the next experiment.

What this benchmark *does* prove is that Calibra successfully composes with an LLM to produce a system that is calibrated about its own knowledge. It refuses on UNKNOWN, hedges on UNCERTAIN, commits on KNOW. That composability is the substrate everything downstream depends on.

**Recurring pattern noted across the Calibra build:**
Every milestone triggered model-shopping detours (DeepSeek -> MiniMax -> Phi -> Gemma -> SmolLM3 -> back to Phi, repeated). The detours were sometimes legitimate research, often procrastination disguised as diligence. The pieces actually shipped during focused work after the detours, not during them. Worth remembering when starting Phase 4.

**Next experiments planned:**
- Phase 3c-v2: adversarial benchmark designed to actually surface LLM hallucination
- Phase 4: production retrieval, multi-belief queries, persistence layer for deployment

---

## Phase 4 Plan (queued April 30, 2026)

Adopt two algorithms from AXIOM (VersesTech/axiom, arXiv:2505.24784):

**4a — Stick-breaking expansion (Algorithm 1 in the paper).**
network.observe(name, value) either updates an existing belief or
spawns a new one based on a surprise threshold tau. Threshold plays
the role of Dirichlet Process concentration alpha. Calibra goes from
hand-authored 30 beliefs to growing its network from conversation.

**4b — Bayesian Model Reduction (Algorithm 2 in the paper).**
Periodic merge step: sample pairs of beliefs, accept merge if it
decreases free energy. Calibra prunes itself to avoid bloat.

**4c — Per-belief reliability tracking (original contribution).**
Log every calibrated_query result and its eventual ground-truth.
Per-belief reliability score discounts confidence when historical
predictions were wrong. Active-inference outcome-based learning.

Sequence: 4a (~3hr) -> 4b (~4hr) -> 4c (larger). Phase 3 work tree
clean at commit 69b5c2b.

---

---

## Phase 4b attempt (May 1, 2026) — paused pending joint-F redesign

Tried to ship Phase 4b (Bayesian Model Reduction) on top of existing
`belief_free_energy_proper`. Hit a real architectural problem and
correctly stopped before shipping a broken merge function.

**The bug.** `belief_free_energy_proper` is a per-belief quantity:
F = KL(posterior || prior) - mean_log_likelihood. Summing per-belief
F across the network does NOT yield a meaningful network-level F for
merge decisions, because per-belief F has no notion of cross-belief
overlap. Merging two beliefs into one folds two self-contained
quantities into one self-contained quantity, and the sum changes in
ways that don't track the actual quality-of-fit of the merged belief
on the joint evidence.

Diagnostic numbers (the failing case):
- user_age (30 obs of value=30) → F = 4.52
- user_height_cm (30 obs of value=175) → F = 55.76
- merged → F = 30.14 (between the two, because mean log-lik averages)
- ΔF = -30.14 → "merge accepted"
- BMR happily merges totally unrelated beliefs. Wrong.

**Path B (mean → sum) was wrong too.** Replacing mean log-likelihood
with total log-likelihood made ΔF identically zero on every test pair
because merged.log_likelihood_sum == sum of inputs and the KL terms
washed out. Reverted (`git checkout brain/core/inference.py`).

**The right fix is Path A — joint-F with observation log.** Belief
needs to store either (a) its full evidence history or (b) a
sufficient sample. F(network) is computed by re-scoring all observed
evidence against the network's joint predictive distribution.
Merging two beliefs requires re-scoring both originals' evidence
under the merged belief's predictive distribution — that's the number
that actually distinguishes redundant merges (high re-scored lls)
from incoherent merges (low re-scored lls).

Estimated work: 2–3 hours of focused design + implementation. Not a
midnight task. Requires:
- Adding evidence_log field to Belief and CategoricalBelief
- Persistence v3 to handle the new field with v1/v2 backward compat
- Joint log-likelihood function in inference.py (separate from the
  existing per-belief belief_free_energy_proper, which stays as-is
  for calibration's reporting purposes)
- BMR's propose_merge using the joint quantity

**Lesson for future-Claude.** Per-belief F is well-defined and works
for the things it was designed for (calibrated_query reporting,
curiosity engine EIG between two beliefs). It is NOT a substitute
for proper variational free energy across a network. The 25 tests
in runner_free_energy_proper.py validated directional invariants
on individual beliefs but never tested compositional behavior
across the network, and so the gap was invisible until BMR needed it.

**State preserved.** BMR scaffolding (bmr.py + test_bmr.py + patcher)
is in `git stash@{0}` labeled "BMR 4b.1 scaffolding — needs joint-F
redesign". `git stash pop` to retrieve. ~600 lines, of which the
NIG merge math (`_merge_nig`), the MergeProposal/apply_merge plumbing,
and the type validation are all reusable. Only the F-comparison
logic in propose_merge needs replacing.

**Phase 4b sequence (revised).**
1. Joint-F implementation: evidence_log + persistence v3 + joint_log_likelihood
2. Pop the BMR stash, replace the F-comparison logic with joint-F
3. Categorical/OpenCategorical merges (was Stage 4b.2)
4. Sweep + edge rewriting (was Stage 4b.3)

Phase 4c (per-belief reliability tracking) is independent of F and
can ship before 4b if priorities shift.

State at pause: HEAD e984485, 271 tests passing, working tree clean,
stash@{0} preserved.

---

## Phase 4b resumed and shipped (May 2, 2026)

Yesterday's diagnosis: per-belief F doesn't compose; the right fix is
joint-F with an evidence log. Today: shipped both pieces.

**Phase 4b.0 (commit c4aa4a9).** Joint log-likelihood infrastructure.
- evidence_log field added to Belief, CategoricalBelief, OpenCategoricalBelief
- joint_log_likelihood() and joint_free_energy() in inference.py
- Per-belief log-likelihood helpers using Student-t for NIG (correct
  conjugate predictive)
- Persistence updated to round-trip evidence_log + closed a latent
  bug where saving an OpenCategoricalBelief raised TypeError
- 30 new tests, 301 total passing

**Phase 4b.1 (commit a414671).** BMR wired through.
- _merge_nig now sets evidence_log = a + b on merged belief
- propose_merge builds a hypothetical-merge network clone, computes
  joint_free_energy on both pre- and post-merge states
- 22 BMR tests passing including the two load-bearing math tests
- 323 total passing

**The architectural finding from May 1 was correct.** Path A (joint-F
with evidence log) was the right fix. Path B (mean -> sum on per-belief
F) was a shortcut that didn't work. The 30-minute diagnostic session
that produced the failing-numbers data was time well spent.

**State at end of session:** HEAD a414671, working tree clean, 323
tests passing. BMR functional for NIG-Gaussian pairs. Phase 4b.2
(Categorical + OpenCategorical merges) and 4b.3 (sweep + edge
rewriting) remain. Phase 4c (per-belief reliability tracking) is
independent of BMR and can ship anytime.

---

## Phase 4b complete (May 2, 2026 — afternoon session)

Continuation of the May 2 morning session. Phase 4b finished in full.

**Phase 4b.2 (commit f77a7c0).** BMR extended to all belief types.
- _classify_pair() helper: nig / categorical / open_categorical /
  plain_gaussian / cross_type
- _merge_categorical(): Dirichlet alpha sum on posteriors. Prior
  inherits a's prior (single-belief, not summed) — Fix A. Categories
  present only in b's prior get folded in to avoid zero-prior infinity
  in KL.
- _merge_open_categorical(): concat canonicals, greedy re-cluster at
  max(a.threshold, b.threshold). Lower-count canonical absorbed into
  higher-count one.
- propose_merge / apply_merge dispatch on _classify_pair.
- Cross-type and plain-Gaussian raise ValueError (was
  NotImplementedError in 4b.1).
- _BELIEF_COMPLEXITY_TAX = 1.0 added to joint_free_energy (Fix B).
  Required because Categorical and OpenCategorical merges have NO
  accuracy improvement (proportions invariant); without per-belief
  parameter tax, ΔF degenerates to 0. AXIOM uses similar
  per-component complexity costs. We discovered the same need
  empirically.

**Phase 4b.3 (commit 13a00e1).** bmr_sweep automation.
- BMRSweepResult dataclass: full audit data per sweep.
- _rewrite_edges_after_merge: redirects edges from loser to winner,
  sums weights on collision, drops self-loops.
- _find_merge_candidates: hybrid (top-3 by embedding + K random).
- bmr_sweep: orchestrates with stale-candidate skipping and
  cross-type filtering.

**State at end of session:** HEAD 13a00e1, working tree clean,
352 tests passing. Phase 4b COMPLETE end-to-end.

**Two architectural findings worth remembering:**

1. **Joint-F doesn't compose for free** — per-belief F doesn't
   compose across the network (May 1 finding, fixed in 4b.0).

2. **Accuracy-invariant merges need explicit complexity penalty**
   — Categorical and OpenCategorical merges produce the same
   predictive distribution as their inputs, so without a per-belief
   parameter tax (BIC-style), BMR has no signal to prefer fewer
   beliefs (May 2 finding, fixed in 4b.2).

**Resume protocol** for next session:
  cd ~/brain-experiments
  git log --oneline -8
  git status
  python -m pytest brain/tests/ 2>&1 | tail -3
  tail -50 LAB_NOTEBOOK.md

**What's next:**
- Phase 4c (per-belief reliability tracking, F-independent) — 5-7 hrs
- Phase 5.x (LLM extraction + governance) — bigger lift
- Phase 4c is the more novel contribution; Phase 5 is the bigger
  product unlock. Either order is defensible.
## 2026-05-04 — Six phases shipped: 4c.1b, 4c.2, 4d, 4f, 4e, 5.1

Test count 376 → 448 across two work blocks. ~30 minutes of execution per block (the rest was tooling/setup overhead). All commits clean of co-author trailers (had to filter-branch out three RuFlo trailers post-hoc). Branch pushed to `github.com/gowdaharshith1998-lang/CALIBRA`.

### Block 1 — Daytime via Ruflo + Claude Code (3 phases, 376 → 410)

#### Phase 4c.1b — `_apply_reliability_gate` integrated into `calibrated_query`
Pattern B integration. `confidence = belief.confidence()` replaced at both calibrated_query sites with the gated three-line block. All 16 reasoning-string returns (8 Gaussian + 8 Categorical) get the gate suffix when track record exists.

#### Phase 4c.2 — Auto-detect confirms/contradicts on update()
Three per-belief-type matching policies driving n_confirmed/n_contradicted automatically. Factored `MatchOutcome` enum + `_pre_update_evaluate` per type. NIG uses surprise thresholds (log(2.0) confirm, log(20.0) contradict). Categorical uses mode-match / rare-category. OpenCategorical piggybacks on existing `_find_matching_canonical` (zero extra encodes).

#### Phase 4d — Looped belief refinement (Parcae-inspired)
`refined_observe()` loops routing → check → re-rank until convergence (margin > threshold OR stable top across two loops) or max_loops fallback. Lives in `hierarchy.py` (NOT `network.py` as the original spec said) because that's where `observe()`, `find_nearest_belief()`, and `BeliefRetriever` actually live.

### Block 2 — Overnight via Claude Code auto-mode (3 phases, 410 → 448)

#### Phase 4f — Per-belief volatility-driven decay rates
`volatility` and `decay_rate` properties on all three belief types. `volatility = n_contradicted / (n_confirmed + n_contradicted)`, defaults to 0.5 with no track record. `decay_rate` linearly interpolates between `DECAY_MIN=0.01` (stable) and `DECAY_MAX=0.5` (volatile). Motivated by LLM-DSaR (March 2026) and EvoReasoner (September 2025).

**Deliberate non-wiring:** `decay_rate` is exposed but NOT yet wired into the existing `decay()` method. Reason: `decay()` takes a retention factor (rate=0.99 means slow), not a forgetting rate. Different semantics. Wiring deferred until a general time-based decay loop is added. Documented in code.

#### Phase 4e — Conformal calibration infrastructure (pending real data)
TECP-style split conformal implementation citing Kang et al. 2025 (MDPI Mathematics 13(20):3351). `ConformalCalibrator` class with `calibrate()`, `threshold()`, `coverage_on()`. Nonconformity score `s_i = 1 - confidence_i`, threshold at `ceil((n+1)(1-α))/n` empirical quantile of correct-example scores. `wrap_calibrated_query` adapter attaches a `conformal_pass` flag without changing existing `KnowledgeState` dispatch.

**Deliberate scaffolding-only:** Synthetic calibration fixture is for unit tests ONLY — clearly marked in module docstring, fixture file, and commit message. Real coverage guarantees require real data, which will come from the LoCoMo benchmark when that lands. Phase 4e.real_calibration is the production path.

#### Phase 5.1 — Extraction layer infrastructure
`brain/extraction/` module: `Triple` dataclass, `Extractor` ABC, `MockExtractor` (tests), `RegexExtractor` (six deterministic patterns), `pipeline.observe_text()`. Three LLM adapter stubs (`OpusExtractor`, `OllamaExtractor`, `GenericLLMExtractor`) all raise `NotImplementedError`. Prompt templates pre-written as module constants per Zhao et al. 2025 consensus.

**Deliberate scaffolding-only:** No LLM adapter wired. That's Phase 5.1b — needs a model choice (Phi-4 via Ollama? Opus via API? Llama 3.3?), validation on real text, and governance from Phase 5.2.

### Spec defects caught and corrected (record permanently)

Six spec defects of mine caught during execution:

1. **Default reliability is 0.5, not 1.0.** Laplace smoothing means a fresh belief returns `(0+1)/(0+0+2) = 0.5`. Pattern B as literally specified would have halved every confidence in the baseline, breaking 13 tests. Fix: gate fires only when `(n_confirmed + n_contradicted) > 0`. Fresh beliefs treated as effective_reliability=1.0; baseline preserved.

2. **8 returns vs 16 returns.** Spec said "8" because I was looking at one branch. Reality: 16 (8 Gaussian + 8 Categorical). Both branches need the gate suffix. Pattern B handles this naturally because each branch defines its own local `_gate_suffix`.

3. **OpenCategoricalBelief is not in calibrated_query dispatch.** Test #11 of test_calibration_reliability.py couldn't pass as written. Resolution: test the helper directly on OpenCategoricalBelief, don't expand calibrated_query scope. Dispatch expansion deferred to a hypothetical Phase 4c.1c.

4. **`refined_observe` belongs in hierarchy.py, not network.py.** The agent caught this — the observation pipeline lives on HierarchicalNetwork, not BeliefNetwork.

5. **Inf-surprise guard.** When every candidate is type-mismatched against the observation (all surprises = inf), naive convergence-check fires and tries to commit a meaningless candidate. Guard added: skip commit when top_surprise is inf; fall through to fallback.

6. **`decay_rate` semantic mismatch with existing `decay()`.** The agent correctly identified that `decay()` takes a retention factor, not a forgetting rate, and refused to wire `decay_rate` into it. Property exposed and tested; wiring waits for a proper time-based decay loop. This was the right call.

### Process notes

**Ruflo / swarm experiment:** The 8-agent SendMessage pipeline collapsed because spawned subagents lacked SendMessage and Bash/Edit permissions. Fell back to single-agent sequential execution (which is just regular Claude Code with Ruflo's hooks). Swarm parallelism never materialized on this codebase. The Ruflo install (264 files, 77K insertions) is dormant in the repo. Worth knowing for future runs — probably a non-issue for sequential phases, may be worth revisiting on a 50+ file phase like Phase 6 protocol layer.

**Auto-mode for unattended runs:** Claude Code's auto-mode (Shift+Tab to cycle) handled Bash + Edit permissions for the overnight run without babysitting. Worked cleanly for the three-phase build. Worth keeping for future overnight queues.

**Co-author trailer cleanup:** Ruflo's commit templates injected `Co-Authored-By: RuFlo <ruv@ruv.net>` into all three overnight commit messages. Cleaned up post-hoc with `git filter-branch --msg-filter`. Added a project rule to CLAUDE.md to prevent recurrence.

**GitHub remote:** Added remote for the first time today. Repo at `github.com/gowdaharshith1998-lang/CALIBRA` (private). All branches pushed. Personal Access Token authentication via HTTPS.

### Velocity

- 6 phases shipped in 2 calendar days
- ~60 minutes of actual code execution time (30 min daytime, 30 min overnight)
- ~3 hours of supporting overhead (Ruflo install/setup, GitHub remote setup, commit cleanup, escalation rounds)
- Real ratio: ~3.5x overhead to execution

The roadmap's "12 month" plan is now visibly a 4-6 week plan if pace holds. LoCoMo benchmark (the empirical proof of the AGI infrastructure thesis) is reachable in 1-2 more work sessions.

### Resume protocol

Branch `active-inference` is at HEAD with the 4c.1b → 5.1 commits all pushed clean (no co-author trailers, no orphaned references). 448 tests passing. Working tree clean except for Ruflo runtime dirs (gitignored).

**Next session pickup options:**

1. **Phase 5.1b (Phase 5.1 wiring)** — pick a model, validate extraction reliability, wire one real LLM adapter
2. **Phase 5.2 (governance)** — depends on 5.1b; rejects bad extractions, audit log
3. **Phase 5.3 (evolutionary intent)** — project-scoped sub-networks
4. **Phase 6.x (protocol layer)** — provider-agnostic LLM interface; the engineering blocker for the "any LLM" thesis
5. **LoCoMo benchmark experiment** — empirical proof of the AGI infrastructure thesis; the highest-leverage strategic move; needs Phase 5.1b first to feed real text into Calibra

Recommended: do 5.1b briefly (just enough to feed real text), then jump to LoCoMo. Don't get stuck building governance and intent before validating the thesis empirically.


---

## 2026-05-04 — Phase 6.3 LoCoMo partial run

Both gating blockers resolved; harness exercised end-to-end on real
LoCoMo data (`locomo10.json`, Maharana et al., ACL 2024).

30-question subset (3 conversations × 10 questions):
- claude-baseline (full transcript): EM 0.067 / F1 0.266 / J 0.300
- calibra-on-claude (regex-only, drain disabled): 0.0 across the board

Honest finding: regex extraction produces ~nothing from LoCoMo's
narrative dialogue, so calibra-arm context blocks were empty for
every question. Producing a defensible Calibra-vs-baseline number
needs `ClaudeCodeExtractor` running per turn — ~40 hours of compute
for the full dataset, ~5 hours for a 200-Q stratified subsample.

Full report: `benchmarks/locomo/results/REPORT_2026-05-04.md`.
Status: `phase_6.3.partial` shipped; production-grade run deferred.

---

## 2026-05-04 — Phase 6.4 LoCoMo defensible benchmark (n=500)

Full paper-grade run with Sonnet-on-Sonnet extraction and 500 stratified questions.

| Arm | F1 (95% CI) | J-score |
|-----|-------------|---------|
| Sonnet-baseline | 0.1439 [12.8%, 16.1%] | 0.524 |
| Calibra-on-Sonnet | 0.0046 [0.3%, 0.7%] | 0.232 |
| Δ F1 (paired) | **−0.1394** [−15.6%, −12.3%] | — |

CI excludes zero — statistically significant **regression**. Calibra is 13.9 F1 points worse than
the Sonnet baseline on LoCoMo.

**Root cause (honest):** The calibra prompt says "If you don't know, say 'I don't know'", and with
only top-5 recalled beliefs from a 50-turn drain, the recalled context almost never contains the
specific fact being asked. Result: Calibra answers "I don't know" for ~99% of questions. The
extraction is working (mean 49.8 beliefs/conv, mean confidence 0.342) but the recall precision
is insufficient: 5 beliefs from a 50-belief brain don't cover the specific fact 90%+ of the time.

**Not a refusal problem — a recall coverage problem.** The drain cap (50 turns / 300+) means
Calibra only sees ~17% of the conversation. Most questions require facts from the uncaptured 83%.

**Per-category Δ F1:**
- single_hop: −0.137 | temporal: −0.036 | open_ended: −0.098
- multi_session: −0.258 | adversarial: 0.000 (unmeasurable, gold="" in dataset)

**Structural findings:**
1. Extraction works (500 triples extracted, ~50 beliefs/conv) but recall coverage is the bottleneck.
2. A full drain (300+ turns) might close the gap but would take 8+ hours of compute per arm.
3. The baseline gets to see the FULL conversation transcript — fundamentally different information budget.
4. This is an unfair comparison: baseline has 300+ turns of context, calibra has 50-turn drain window.

**What this unlocks for Phase 6.5:**
- Full-drain run with Haiku extraction (~10× cheaper, ~3hr wall time)
- Higher recall limit (limit=15 vs limit=5)
- Adversarial scorer (LLM judge, not string match)
- Fair comparison: give calibra the same number of facts as the baseline sees

Full report: `benchmarks/locomo/results/REPORT_2026-05-05.md`.

---

## 2026-05-05 — Reflective cognition burst (Phases 5.24–5.27)

Shipped four sequential waves on `active-inference` + docs reconciliation.

**Test trajectory (repo-wide `pytest`, `CALIBRA_DRAIN_DISABLED=1`):**
703 → 715 → 730 → **740**

**Commits:**
- `9e9d634` — Phase **5.24**: interference reasoning orchestrator (`brain/curiosity/interference_reasoner.py`) + exports + tests (**+12 tests**)
- `e75a724` — Phase **5.25**: meta-cognition package (`brain/metacognition/*`) + tests (**+15 tests**)
- `9aae36a` — Phase **5.26**: reflective composition (`brain/metacognition/reflective.py`) + OpenCategorical `calibrated_query` + open-categorical free-energy term + tests (**+10 tests**)
- Phase **5.27**: roadmap + lab notebook reconciliation (**+0 tests**) — see `git log -1` on `active-inference` for the final hash (this entry is part of that commit; embedding the hash here caused amend-churn).

**Novelty note (engineering, not claim-staked science):** `reflective_query()` treats interference mode as a *multiplicative modulation* on meta-confidence. Quick literature skim found operational noncommutativity framing for sequential metacognition (arXiv:2604.04938) and abundant calibration/metacognition work — but not a clean published identity mapping “interference mode ↦ calibration meta-confidence”. Treat as Calibra-specific heuristic until benchmarked.
