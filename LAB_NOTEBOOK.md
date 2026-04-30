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
