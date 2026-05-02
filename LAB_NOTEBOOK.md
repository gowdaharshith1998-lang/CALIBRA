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
