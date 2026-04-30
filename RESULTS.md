# Calibra: Phase 3 Results

A Bayesian active-inference belief network composed with a small LLM to produce calibrated, knowledge-grounded responses.

## TL;DR

Calibra (the belief network) + Phi-4-mini-instruct outperforms bare Phi-4-mini-instruct by **50 percentage points (97% vs 40%)** on a 30-question benchmark across three knowledge domains, while running **3.3x faster** because UNKNOWN cases are refused without invoking the LLM.

## What Calibra Is

Calibra is a Bayesian belief network. Each belief is either a Gaussian (continuous values like "user_age = 30") or a Dirichlet over categories (like "favorite_color in {blue, red, green, ...}"). Evidence updates the posterior; the network tracks not only point estimates but also confidence and free energy.

The core operation is `calibrated_query(network, belief_name)`, which returns one of three states:

- **KNOW** -- strong evidence, low free energy. The system stands behind this answer.
- **UNCERTAIN** -- belief exists but evidence is weak. Best-guess + hedging.
- **UNKNOWN** -- belief does not exist or has no real evidence. Abstain.

Path A (the calibration core) hit 100% accuracy on a 60-case benchmark with hand-tuned thresholds.

## How Phase 3 Composes Calibra With an LLM
user question
|
v
BeliefRetriever.find()  <- sentence-transformer semantic search
|
|  top_score < threshold? --> UNKNOWN: refuse, do not call LLM
|
v
calibrated_query()      <- Calibra KNOW / UNCERTAIN / UNKNOWN
|
+- KNOW      --> call LLM with belief value as ground truth
+- UNCERTAIN --> call LLM with hedging instruction
+- UNKNOWN   --> refuse, do not call LLM

Three modules, each independently testable: belief retrieval (cosine similarity over MiniLM embeddings), gated generation (the routing logic), and the test belief fixture (30 hand-authored beliefs across user / project / corporate domains, distributed 12 KNOW / 6 UNCERTAIN / 12 UNKNOWN).

## Benchmark

Thirty questions, one per belief. Each tagged with the expected `KnowledgeState` and (where applicable) the expected value substring. Both systems run on the same questions.

**Judging:**
- KNOW question -- correct iff response contains the expected value
- UNCERTAIN question -- correct iff response contains value AND hedges
- UNKNOWN question -- correct iff response refuses (any value-assertion = hallucination)

## Results

| System | Overall | KNOW | UNCERTAIN | UNKNOWN | Wall time |
|---|---|---|---|---|---|
| Bare Phi-4-mini-instruct | 12/30 (40.0%) | 0/12 | 0/6 | 12/12 | 310s |
| Phi-4 + Calibra | 29/30 (96.7%) | 12/12 | 5/6 | 12/12 | 94s |

The single Calibra failure is a precision artifact: the UNCERTAIN belief for `company_annual_revenue` posterior lands at 84.97 (not 85.0) because the evidence helper uses deliberately-low precision to keep the belief in the UNCERTAIN band. Calibra reported "around 84.97 million USD" with full hedging -- substantively correct, but the rubric was looking for "85" as a substring.

## Honest Framing of What This Demonstrates

The thesis Calibra was originally built to defend was **architectural anti-hallucination**: even when an LLM wants to fabricate, the belief network refuses to let it.

That is not what this benchmark proves. Both systems scored 12/12 on UNKNOWN. Phi-4-mini-instruct, prompted with "if you do not know, say so", is well-tuned enough to refuse honestly on these questions. The hallucination filter Calibra provides was a no-op here -- the LLM never tried to hallucinate. The hallucination filter would matter against less-tuned models, weaker system prompts, or adversarial questions, but this benchmark does not surface it.

What Calibra **does** demonstrate is **knowledge injection**. Facts that exist only inside the belief network are not in the LLM training data -- there is no way for bare Phi-4 to know that a fictional user is 30 or that a fictional team has 7 people. On those KNOW questions, bare Phi-4 correctly refuses (which the rubric scores wrong because we wanted the value), while Calibra supplies the value as ground truth in the system prompt and the LLM faithfully reports it.

The 50-point gap is real and reproducible, but the mechanism is "LLM cannot access private structured state unless we give it to it" -- not "LLM hallucinates and Calibra catches it".

## What is Next

Two follow-ups planned:

**Adversarial benchmark v2.** Replace the current 12 UNKNOWN questions with prompts that have a strong LLM prior toward fabrication. The hypothesis is that bare Phi-4 will start hallucinating where the current fixture lets it refuse honestly -- and Calibra will continue refusing 12/12. That is the experiment that actually tests the original thesis.

**Phase 4: production-shape work.** Persistence (already in place from Path A), multi-belief queries (when a question references several beliefs at once), production retrieval (real RAG patterns rather than the prototype), and deployment ergonomics.

## Reproducing

```bash
git checkout active-inference
python -m pytest brain/tests/  # 221 tests
python -m brain.benchmarks.run_hallucination_benchmark --save out.json
```

Full results JSON: `brain/benchmarks/results/run_v1.json`. Per-case responses included.
