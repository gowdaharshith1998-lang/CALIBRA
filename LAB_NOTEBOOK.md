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
