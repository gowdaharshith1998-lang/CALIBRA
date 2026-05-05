# MASTER_ROADMAP.md — Calibra: The Complete Vision

**Written:** May 4, 2026
**Author:** Claude (synthesizing every session in /mnt/project/brain_pj1.txt and /mnt/transcripts/)
**Reading time:** 30-40 minutes
**For:** Hg, as the single source-of-truth document for what Calibra is, what it becomes, and what we've deliberately decided not to build.

---

## How to read this document

The vision has four concentric layers. Each layer is a real plan; later layers depend on earlier ones; rejecting a later layer doesn't invalidate the earlier ones.

| Layer | Description | Time horizon | Status |
|---|---|---|---|
| **0** | Shipped foundation | Done | **740 tests passing** (verified `pytest`, May 5 2026), on origin/active-inference |
| **1** | Calibra v1 — calibrated memory layer | 4-8 weeks | Phase 6.x in flight tonight |
| **2** | Multi-system cognitive architecture | 6-12 months | Designed, not started |
| **3** | Quantum-inspired classical implementations | 6-18 months | Agreed, not scheduled |
| **4** | Brain-inspired AGI moonshot | 2-5 years | Thesis, not roadmap |

Plus two appendices:
- **A** — What we deliberately rejected and why
- **B** — Open questions that don't have answers yet

This document supersedes CALIBRA_VISION.md from May 2 (which only covered Layers 0-1).

---

# LAYER 0 — What's already built

You have shipped a foundation that no other AI memory product currently matches in this combination. In plain words:

**The brain grows itself from scratch.** Tell it a new fact, it spawns a new belief node. Tell it a fact about something it already knows, it updates the existing one instead of duplicating. The routing decision uses sentence-transformer embeddings (`all-MiniLM-L6-v2`) and cosine similarity above a threshold. This is the `observe()` primitive in `hierarchy.py`.

**Numbers get proper Bayesian treatment.** Every numeric belief is a Normal-Inverse-Gamma (NIG) distribution. Updates are conjugate, closed-form, mathematically exact. Variance is a real tracked quantity, not a fake confidence number. Same math VBGS uses for 3D Gaussian splatting.

**Strings cluster semantically.** "Software engineer" and "software developer" merge into one canonical belief automatically. `OpenCategoricalBelief` does this, embedding-clustered Dirichlet, threshold tuned at 0.80 from real data.

**The brain knows what it doesn't know.** `calibrated_query` returns one of three states — KNOW, UNCERTAIN, UNKNOWN. 100% accuracy on the original 60-case benchmark. The load-bearing primitive that makes any LLM stop fabricating.

**The brain self-corrects.** Bayesian Model Reduction (BMR) merges redundant beliefs using joint variational free energy as the merge criterion. Adapted from AXIOM Algorithm 2 (Heins et al., May 2025) — gameworld agents extended to language understanding.

**Per-belief reliability tracking** (Phase 4c series). Every belief tracks its own track record — confirmed counts, contradicted counts, derived reliability score. `calibrated_query` gates on `confidence × reliability`, not just confidence. This is *Calibra's signature contribution* — no other system has this.

**Auto-detected confirmations and contradictions.** When new observations arrive, Calibra mechanically decides whether they support or contradict existing beliefs and updates the track record without external supervision.

**Looped belief refinement** (Phase 4d). Inspired by Parcae (2026) and the looped-transformer literature. The brain re-examines uncertain answers iteratively until convergence or max-loops.

**Volatility-driven decay** (Phase 4f). Stable beliefs decay slowly (rate ~0.01); volatile beliefs decay fast (rate ~0.5). The system learns which is which from contradiction history.

**Conformal calibration scaffolding** (Phase 4e). TECP-style split conformal (Kang et al. 2025). Once fed real data, gives mathematical coverage guarantees.

**Extraction layer scaffolding** (Phase 5.1). Triple dataclass, abstract Extractor, RegexExtractor with six patterns, three LLM adapter stubs.

**Joint variational free energy at network level** (Phase 4b.0). Network-wide F that's mathematically correct (sign fixed in Stage 4 of the free-energy fix). Calibra is one of the first production systems computing this properly.

**740 tests** guard everything (was 448 at roadmap draft time — the count moved as phases landed).

---

# LAYER 1 — Calibra v1 (the calibrated memory layer)

This is what's actively shipping. The four-phase Phase 6 spec running tonight is the bulk of Layer 1.

## 1.1 Calibra MCP server (Phase 6.0 — running)

**What it does in plain English.** Calibra becomes a tool that any MCP-compatible AI (Claude Code, Cursor, Continue, Cline, ChatGPT desktop, future agents) can use to remember facts and check whether it actually knows something before answering.

**Hybrid scope.** Global brain at `~/.calibra/global.json` (facts about you across all projects) plus per-project brain at `<cwd>/.calibra/project.json` (facts specific to one codebase). Queries merge both at runtime.

**Hybrid extraction.** RegexExtractor runs synchronously on every observation. LLM extraction queues asynchronously for later processing. No turn waits on the LLM; nothing gets lost.

**Eight tools exposed:** `observe`, `observe_text`, `observe_global`, `query`, `recall`, `status`, `list_beliefs`, `forget`.

## 1.2 Agent library bootstrap (Phase 6.0c — running)

**What it does.** Calibra reads all 98 markdown files in `.claude/agents/` and ingests each agent's specialty as global beliefs. Then a new tool `calibra.recall_agent(task_description)` returns the top-K agents most relevant to a given task — a routing helper.

**Why this matters.** First demonstration of Calibra's value on its own toolchain. Eat-your-own-dogfood at the meta level.

## 1.3 LoCoMo benchmark harness (Phase 6.1 — running)

**What it does.** Drives `claude -p` headless mode through 50 LoCoMo conversations × 81 questions in two arms — Calibra-on-Claude vs Claude-baseline. Produces F1 + J-score numbers.

**The number this produces** is the empirical anchor for every funding pitch, blog post, and paper draft for the next year.

## 1.4 LoCoMo run (Phase 6.2 — running)

The actual benchmark run. Output: REPORT.md with aggregate scores, sample-question comparisons, honest commentary on where Calibra helps and where it doesn't.

## 1.5 Governance pipeline (Phase 5.2 — **SHIPPED**)

**Status update (May 5 2026):** Implemented under `brain/governance/` (three filters: evidence / logical / evolutionary intent), with tests in `brain/tests/test_governance_filters.py`.

DIAL-KG inspired three-stage filter on every proposed update:

- **Evidence filter** — every belief must carry a source. No source, rejected.
- **Logical filter** — does this contradict an existing high-reliability belief? If yes, quarantine and kick to LLM resolution.
- **Evolutionary intent filter** — has this belief been stable for 200+ observations? Reject single-observation flips without strong corroboration.

The third filter is genuinely novel. Not in DIAL-KG. Not in Mem0. Not in Hindsight. Adapted from Friston's active inference but applied to graph structure rather than perception.

## 1.6 Reflective cognition composition (Phases 5.24–5.26 — **SHIPPED**)

This is the “architectural payoff” wiring: parallel-hypothesis interference (Layer 3.3 application) composed with a meta-cognition layer (Idea 1 / Layer 2.10 prototype) into a single query API.

- **5.24 Interference reasoning orchestrator:** `brain/curiosity/interference_reasoner.py` — `OpenCategoricalBelief` top-2 contention → phase-encoded hypotheses → interference-weighted EIG + templated curiosity question.
- **5.25 Meta-cognition layer:** `brain/metacognition/` — `MetaBelief` track record + `meta_query()` layered over `calibrated_query()` (additive API).
- **5.26 Reflective query:** `brain/metacognition/reflective.py` — `reflective_query()` composes base calibration + meta calibration + (optional) interference modulation.

**Supporting fix shipped with 5.26:** `calibrated_query()` now supports `OpenCategoricalBelief` (mirrors categorical semantics using canonical probabilities), and `belief_free_energy_proper()` includes an open-categorical Dirichlet-complexity term so calibration outputs remain coherent in tests.

## 1.7 Continual learning hooks (Phase 5.5)

Real-time updates from interactions. Every accepted suggestion strengthens relevant beliefs; every rejection weakens them. Online beta updates. Conflict resolution when feedback arrives out of order.

## 1.8 LLM adapter wiring (Phase 5.1b)

Pick one model — Phi-4 via Ollama, or Opus via API key when budget allows — and wire it as a real `OllamaExtractor` or `OpusExtractor`. This unlocks the "feed it freeform text" workflow that Layer 2+ needs.

## 1.9 OMNIX MVP (Phase 6.x commercial)

**The packaging.** VS Code extension and Cursor variant. Before any AI coding suggestion, query Calibra. KNOW → answer normally. UNCERTAIN → hedge or ask. UNKNOWN → refuse to fabricate.

Plus codebase ingestion (walk a repo → per-project knowledge graph) and continuous learning from user feedback (accepted suggestions strengthen beliefs, rejected ones weaken).

**Pitch:** "Other AI coding tools confidently hallucinate. OMNIX admits when it doesn't know. Built on Calibra — the first calibrated knowledge layer for LLMs."

## 1.10 What Layer 1 is at completion

Six things at once:
1. Bayesian belief network with proper conjugate priors
2. Self-growing, self-pruning knowledge graph
3. Calibrated ignorance layer (KNOW/UNCERTAIN/UNKNOWN)
4. Three-gate governance (evidence + logical + evolutionary intent)
5. Continually-learning system with online reliability updates
6. Drop-in MCP layer for any LLM

**Competitive position.** Mem0 ($24M raised, 91.6% LoCoMo), Hindsight (91.4% LongMemEval, MIT-licensed), SimpleMem (64% boost over Claude-Mem), Zep/Graphiti (temporal KG), Memanto (vector-only), Mastra OM (94.87% LongMemEval). Calibra differentiates on **calibrated correctness** — getting the right answer AND knowing when you're wrong. This is a different metric than raw accuracy, less sexy in benchmarks, more important in production.

---

# LAYER 2 — Multi-system cognitive architecture

Calibra v1 is a single memory system. Layer 2 extends it into the multi-system architecture biological brains actually use.

## 2.1 Multi-system memory with different physics

Real brains don't have one memory store. They have four systems with different update rules, retention windows, and access patterns:

**Working memory (~7 items, fast, volatile).** What you're actively thinking about right now. Lasts seconds. Implemented via Modern Hopfield Network (Ramsauer et al. 2020) — content-addressable, mathematically equivalent to attention but biologically plausible. Fast read/write between Calibra layers.

**Episodic memory (autobiographical events).** What happened to you, in order. Timestamped. Replays during consolidation. Different access pattern than facts — temporal cues, not semantic similarity.

**Semantic memory (facts).** What you know about the world. Calibra v1 is mostly this.

**Procedural memory (skills, policies).** How to do things. Not propositional. Encoded as action sequences or learned policies. Different storage mechanism entirely.

**Why this matters.** Transformers cram all four into one undifferentiated parameter blob plus a fixed context window. That's why they "lose the middle" of long contexts and can't update knowledge without retraining. Multi-system memory fixes both.

**Algorithm names per system:**
- Working: Modern Hopfield (Ramsauer 2020), or Sparse Distributed Memory (Kanerva)
- Episodic: vector-temporal hybrid with time-decayed retrieval
- Semantic: Calibra v1 belief network
- Procedural: behavior cloning + reward-weighted update, or symbolic skill library

## 2.2 Sleep / consolidation loop

**What it does in plain English.** When the system is idle, it replays recent experiences from working memory, finds patterns, consolidates short-term to long-term, prunes weak edges, integrates new knowledge with old.

**Why this matters.** It's how brains do continuous learning without catastrophic forgetting. Transformers train once and freeze; brains rewrite themselves every night.

**Algorithm name.** Hippocampal replay + neocortical consolidation. The classical model: working memory holds today's experiences; sleep replays them through the semantic memory; weights update slowly via Hebbian-style rules; episodic traces fade as semantic patterns absorb their content.

**Implementation in Calibra:** an offline `consolidate()` loop that runs when the MCP server is idle. Walks the episodic buffer, generates pattern hypotheses, runs them through BMR (which we already have), creates new high-level concept nodes for repeating patterns, prunes beliefs whose reliability has decayed below threshold.

This is genuinely novel for an LLM memory layer. Mem0/Hindsight/Zep all just append. None of them consolidate.

## 2.3 Curiosity engine

**What it does.** Active exploration. Pick the belief whose answer the system is most uncertain about, generate a hypothetical observation, compute the expected information gain, decide whether to investigate.

**Why this matters.** This is the bridge between passive belief tracking and goal-directed behavior. It's also Phase 2 in the original brain-experiments roadmap (Week 3-4, never built).

**Algorithm name.** Expected Information Gain (EIG) maximization. Pick `argmax_q E[KL(P(beliefs|q) || P(beliefs))]` — the question that most reduces posterior uncertainty.

**Implementation hook.** We already have the EIG primitive in `inference.py`. The curiosity engine is a wrapper that orchestrates: pick uncertain belief → generate candidate questions → score by EIG → emit highest scorer as the next thing to ask the user (or the next thing to look up via tools).

## 2.4 Hopfield associative memory + Sparse Distributed Memory

**Hopfield (Ramsauer et al. 2020).** Content-addressable memory. Give it a noisy or partial cue, it returns the closest stored pattern. Mathematically equivalent to attention with exponential energy function. Memory capacity scales exponentially with dimension.

**Sparse Distributed Memory (Kanerva 1988).** High-dimensional binary vectors. Similarity preserved through random projection. Different mathematical properties than embedding cosine similarity — particularly good at compositional recall (retrieve based on partial feature overlap).

**Why both.** They have different strengths. Hopfield for "complete this pattern." SDM for "find anything that shares these features." Working memory uses Hopfield; long-term semantic uses SDM-flavored embeddings; the combination handles cases where either alone fails.

## 2.5 Reference frames per concept (Hawkins / Thousand Brains)

**The big architectural insight.** Right now, when Calibra has a belief about "coffee cup," it's one entry — one name, one canonical embedding, one set of stats. Hawkins' Thousand Brains theory says biological cortex doesn't work this way. Every cortical column maintains thousands of reference frames per concept: cup-from-above, cup-from-the-side, cup-being-held, cup-with-coffee, cup-half-full, cup-broken.

**Why this matters.** It's why humans can recognize a coffee cup from any angle, in any context, with one example. Transformers need millions because they have flat embeddings. Reference frames give one-shot learning for free.

**Implementation in Calibra.** Each belief gets a `reference_frames` dict instead of a single canonical. Each frame is a (context, vector) pair where the context is something like "viewed-from-above" or "in-cooking-context." Recall queries activate the frame that matches the current context.

**Honest assessment.** This is the hardest item in Layer 2. Hawkins' theory works for sensorimotor (vision, motor). Nobody has cleanly applied it to language yet. BriLLM is the closest attempt — got to GPT-1 performance trained from scratch with brain-architecture. Our version would be language-flavored reference frames bolted onto Calibra's existing belief structure.

## 2.6 Multi-agent debate / consensus

**What it does.** Multiple Calibra-augmented agents debate a question and reach a more reliable answer than any one alone. Each agent runs its own belief network (or shares the network but applies different prompting strategies). They take turns critiquing each other; consensus emerges.

**Algorithm names.** DebUnc (uncertainty-aware multi-agent debate), MAD-Adaptive-Stability, MACI (Multi-Agent Consensus with Inference), Free-MAD. Active 2025-2026 research lines.

**Why this matters.** Single-agent answers are limited by single-agent reasoning. Debate amplifies the gains from calibration — when one agent says KNOW and another says UNCERTAIN about the same fact, the disagreement itself is a signal. Conformal social choice theory (Conformal Social Choice paper) gives provable error bounds on debate outcomes.

## 2.7 Temporal knowledge graph proper

**What it does.** Beyond per-belief decay, every fact gets `valid_at` and `invalid_at` timestamps on every node and edge. The graph supports queries like "what did Calibra believe about X on March 15?"

**Algorithm names.** Graphiti (Zep's engine), MemoTime (WWW 2026), EvoReasoner.

**Why this matters.** Some facts are eternally true ("Tokyo is in Japan"). Some are time-bounded ("Hg's job at company X, 2024-2026"). Same belief network needs to handle both without confusion.

**Implementation in Calibra.** Optional `valid_period: (start, end)` field on every belief. Edges get the same. Recall queries can specify a time and the engine filters to facts valid then.

## 2.8 Modular brain-region architecture

**What it does.** Calibra stops being one monolithic graph. Different brain regions for different functions:
- "Hippocampus" — episodic memory + consolidation
- "Cortex" — semantic facts (what we have today)
- "Thalamus" — attention/gating between regions
- "Basal ganglia" — goal selection and skill chaining
- "Cerebellum" — fast prediction (predictive coding errors)
- "Prefrontal" — meta-cognition, the brain modeling itself

**Why this matters.** The brain isn't general intelligence by itself. The neocortex isn't general intelligence by itself. General intelligence emerges from the whole system. Trying to make one network do everything (which is what transformers do) is the architectural mistake the entire field is making.

**This is Layer 2's hardest goal** and also where it stops being engineering and starts being research. Doable in 6-12 months if Layer 1 is solid; never doable if Layer 1 isn't.

## 2.9 The Five-Idea framework (downstream of Layer 2)

From the original April 26 conversation, you locked onto five capabilities the brain should have. They're all downstream of Layer 2 and they're worth restating as named capabilities:

**Idea 1 — The brain models itself.** Beliefs about beliefs. The brain has confidence in its own reasoning, surprise when its predictions about itself fail, and the recursive structure that lets it ask "do I actually know this?" — meta-cognition. Implementation: a separate sub-network whose nodes are entries in the main network. Layer 2.10.

**Status update (May 5 2026):** A first-cut implementation shipped early as Phase **5.25** in `brain/metacognition/` (track-record meta reliability layered on top of `calibrated_query`). The full “prefrontal region” modularization described in §2.8 remains future work.

**Idea 2 — The brain dreams.** Idle-time consolidation that runs the active inference loop without external input. Replays observations, runs counterfactuals, propagates beliefs through itself, integrates uncertain regions. This is Layer 2.2 (the sleep loop) — same idea named differently.

**Idea 3 — The brain admits its own ignorance and acts on it.** Calibra v1 already does this (KNOW/UNCERTAIN/UNKNOWN). It's the load-bearing capability.

**Idea 4 — The brain teaches the LLM.** Flip the relationship. Brain holds judgment; LLM holds expression. Brain is the smart part; LLM is the language interface. This is the architecture the Phase 6.0 MCP server actually implements — Calibra observes everything, decides what's reliable, the LLM consults Calibra before speaking. Layer 1 already realizes this; Layer 2 deepens it.

**Idea 5 — Brains compose with other brains.** Two brains, each modeling a different person, predict each other. Three brains model a small group. This is theory-of-mind in cognitive science. Implementation: a Calibra instance contains beliefs about another Calibra instance's beliefs. Layer 2.11.

The previous Claude noted in April: each of these is roughly 3-6 months of work, done well. Idea 3 is shipped. Idea 4 is partially shipped. **Idea 1 now has a v0 implementation (Phase 5.25) + a composed API (Phase 5.26).** Ideas 2, 5 remain primarily Layer 2 work.

---

# LAYER 3 — Quantum-inspired classical implementations

This is the layer I missed in my earlier summaries. You and the previous Claude *agreed* on three quantum-inspired implementations on April 26, with explicit implementation paths. They're not metaphor; they're real algorithms with peer-reviewed prior art that run on classical hardware.

**Layer 3 design doc**: `docs/LAYER_3_DESIGN.md`  
**Layer 3 references**: `docs/LAYER_3_REFERENCES.md`

## 3.1 QuantumBelief — quantum cognition for contradiction-holding

**What it is in plain English.** A new belief type alongside `Belief`, `CategoricalBelief`, `OpenCategoricalBelief`. Internally, instead of storing `(μ, τ)` (mean and precision), it stores complex-valued amplitudes over multiple incompatible hypotheses. The brain can represent "Hg might be a founder, might be an engineer, evidence is mixed" as a real superposition, not an averaged middle.

**Why it matters.** Classical Bayesian probability literally cannot represent order effects, conjunction fallacies, or simultaneous contradictory beliefs. Quantum probability theory can. There are decades of cognitive science papers showing humans behave quantum-probabilistically on certain reasoning tasks (Busemeyer, Khrennikov, Pothos).

**Algorithm names.**
- Quantum cognition theory (Busemeyer & Bruza)
- Quantum probability theory (Khrennikov)
- Hilbert space representation of mental states
- Unitary evolution operators (rotation in Hilbert space) instead of Bayesian updates
- Measurement-collapse when committing to an answer

**Implementation skeleton:**
```
class QuantumBelief:
    amplitudes: complex[K]   # K incompatible hypotheses
    basis: list[Hypothesis]  # what each amplitude means
    
    def update(self, observation):
        # Apply unitary operator U(observation)
        self.amplitudes = U @ self.amplitudes
    
    def measure(self) -> Hypothesis:
        # Collapse to classical answer with Born-rule probabilities
        probs = abs(self.amplitudes)**2
        return self.basis[sample(probs)]
    
    def confidence(self) -> float:
        # Entropy of the Born-rule distribution
        return 1 - entropy(abs(self.amplitudes)**2)
```

**Test cases where this should beat classical Bayes:**
- Order effects: "Is Linda a feminist? Is Linda a bank teller?" vs reversed order — humans give different answers, classical Bayes can't model this, quantum probability does.
- Conjunction fallacy: P(feminist ∧ bank teller) > P(bank teller) — humans rate this way, quantum probability allows it, classical doesn't.
- Contradiction-holding: belief that survives explicit contradiction without immediate revision.

**Status.** Agreed on as Phase 7-ish. Not currently scheduled. Would slot in after Layer 1 ships and before Layer 2's harder cognitive items.

## 3.2 Tensor networks for compressed memory

**What it does.** When Calibra grows past 5,000 beliefs, the joint distribution gets unwieldy. Tensor networks compress that joint into 1/100th the memory while preserving the math.

**Algorithm names.**
- Matrix Product States (MPS) / Tensor Train (TT) decomposition
- Tree Tensor Networks (TTN)
- PEPS (Projected Entangled Pair States) for higher-dimensional graphs
- Tensor network contraction algorithms

**Why these matter.** They're how quantum simulators run on laptops — represent 2^N-dimensional state spaces in O(N) memory. Calibra's belief joint is exactly the kind of structured high-dimensional distribution they compress well.

**Implementation path.** A persistence-layer enhancement. When network size crosses a threshold (say 10,000 beliefs), the JSON-of-beliefs serialization gets replaced with a TT-format tensor encoding. Reads decompress on demand. Writes update the relevant TT cores.

**Status.** Filed as "engineering, do later when scale demands it." No urgency until Calibra hits 10K+ beliefs in a single brain.

## 3.3 Interference-based reasoning

**What it does.** Currently, when Calibra needs to answer something complex, it picks one belief state and feeds that to the LLM. Interference-based reasoning lets it hold *multiple incompatible belief states in parallel*, get LLM responses for each, and use the interference pattern between responses to guide curiosity — which question to ask next.

**Algorithm names.** Quantum-like interference / poly-logical inference. Active 2025-2026 research.

**Why it matters.** Classical active inference picks one hypothesis at a time. Interference-based reasoning explores multiple incompatible hypotheses simultaneously and uses their interference to decide what's worth investigating. Closer to how humans actually do exploratory reasoning.

**Implementation path.** Wraps around Layer 2.3 (curiosity engine). When the curiosity engine is choosing what to explore, instead of running the active inference loop with one belief state, it runs in parallel with multiple incompatible belief states and computes interference between the resulting EIG distributions.

**Status (May 5 2026):** **Partially shipped** as an application layer on the curiosity stack — Phase **5.24** (`brain/curiosity/interference_reasoner.py`) implements contention fan-out + interference-weighted EIG for `OpenCategoricalBelief`. The broader roadmap vision (parallel LLM responses per hypothesis) is still future work; what exists today is the interference scaffold tied to explicit categorical contenders + phase derivation.

## 3.4 Why these three and not "quantum neural networks"

The previous Claude was explicit: 95% of "quantum-inspired AI" papers are marketing — classical software with quantum vocabulary slapped on top. The three above are different because each does something the classical version provably can't:

- **QuantumBelief** does order effects and conjunction fallacies that classical Bayesian probability can't represent.
- **Tensor networks** compress joint distributions in ways no classical compression scheme matches at scale.
- **Interference reasoning** explores incompatible hypotheses in parallel — single-pass reasoning physically cannot do this.

The line: does the quantum-inspired version do something the classical version can't, or do it measurably better? If yes, it's real. If it's just "we called our weights a wavefunction," it's fluff.

---

# LAYER 4 — The brain-inspired AGI moonshot

This is the *thesis* the architectural choices serve, not a roadmap. Including it because it's why the rest of the work matters.

## 4.1 The bet

A small model (1B parameters or less) wrapped in a properly-built brain-inspired architecture can match or beat trillion-parameter transformers on reasoning benchmarks where the gap matters most:

- ARC-AGI (abstract reasoning)
- GSM8K (multi-step math)
- MMLU-Pro (broad knowledge with reasoning)
- BIG-Bench Hard (compositional generalization)

The bet is that *hallucination, continual learning, and per-task adaptation are architectural problems, not scale problems.* Throwing more parameters at them doesn't fix them. The right structure does.

## 4.2 Why this could work (the strongest argument)

A human brain runs general intelligence on ~20 watts with ~86 billion neurons and ~100 trillion synapses. GPT-5 estimated at 1-2 trillion parameters and uses megawatts. The brain is structurally more efficient by a factor of 100,000x or more. That means an architecture exists that beats current transformers on multiple dimensions of intelligence at 1/100,000th the power. We just haven't found it.

The frontier voices agree the gap is architectural:
- **Yann LeCun** (invented CNNs) — "LLMs are a dead end for AGI." Raised $1B in March 2026 for AMI Labs.
- **Karl Friston** (most-cited living neuroscientist) — "LLMs structurally cannot encode uncertainty."
- **Fei-Fei Li** — World Labs, ~$1B raised, world models from spatial intelligence.
- **Jeff Hawkins** — Thousand Brains Theory, reference frames as the missing primitive.

## 4.3 The six brain principles Calibra captures

1. **Predictive coding** — predict before observing, only compute the surprise. Free-energy principle as the unifying objective.
2. **Multi-system memory with different physics** — Layer 2.1.
3. **Continuous learning without catastrophic forgetting** — Layer 2.2 (consolidation).
4. **Skill reuse** — procedural memory, modular regions, mixture-of-experts with biological gating.
5. **Reference frames per concept** — Layer 2.5.
6. **Extreme sparsity** — only 1-2% of "neurons" active per query (this was your original brain-experiments thesis on adaptive sparsity).

Calibra v1 (Layer 1) captures principle 1 partially. Layer 2 captures principles 2, 3, 5. Layer 3 (quantum-inspired) extends principle 1 with proper handling of contradictions.

## 4.4 What Layer 4 success looks like

Two things, in order:

**Validation:** Calibra-on-SmolLM2 (or Calibra-on-Phi-4) measurably outperforms a vanilla 70B-100B transformer on a benchmark suite that includes calibration, continual learning, and compositional reasoning. Not next-token prediction. The benchmarks where transformers are *structurally* weak.

**Publication:** A paper describing the architecture, the math, and the empirical results. Submitted to NeurIPS, ICML, or ICLR. Citation count over 100 in 12 months. The architecture becomes one of the named alternative paradigms in the field.

That's the "Calibra wins" outcome. It's a 2-5 year research program, not a product roadmap. But it's why the product exists.

## 4.5 What Layer 4 failure looks like

The architectural bet doesn't pay off at scale. Calibra+small-model doesn't beat frontier transformers on hard benchmarks. The intuitions about reference frames and consolidation don't translate to language as cleanly as they do to vision/sensorimotor.

**Even in failure:** Layer 1 still ships as a useful product. OMNIX-as-a-coding-tool-that-doesn't-lie has its own market. Mem0 has $24M raised on a less rigorous version of Layer 1. The work isn't wasted; the moonshot was upside.

---

# APPENDIX A — What we deliberately rejected and why

These were discussed seriously and explicitly filed as not-on-the-roadmap. Documenting so they don't keep coming back as "did we forget this?"

## A.1 True quantum hardware

**The claim.** Quantum computers (IBM, Google, IonQ) could speed up some part of Calibra.

**Why rejected.** Quantum hardware doesn't run on a Lenovo Yoga. Current quantum computers can't even do basic neural network inference faster than a CPU. Decades from being practical for what we're building. If quantum hardware becomes useful for this kind of work, we revisit.

## A.2 Penrose-Hameroff microtubule quantum cognition

**The claim.** Consciousness arises from quantum effects in brain microtubules. If true, classical computers fundamentally can't replicate it.

**Status.** Validated as legitimate physics — the universe-as-quantum-information thread (Wheeler, Lloyd, Feynman, Seth Lloyd) is mainstream physics, not fringe. Microtubule quantum effects no longer dismissable after the 2020-2024 experimental papers (Babcock 2024, Saxena 2020, Singh 2021).

**Why rejected for Calibra.** Even if the brain is quantum, your laptop isn't. We can't replicate quantum computation on a classical CPU. The lesson "the gap between brains and AI may be larger than 100,000x and the missing piece may be genuinely quantum" is true and acknowledged. It just doesn't change what we can build today.

## A.3 Spiking Neural Networks (SNNs) as Calibra's substrate

**The discussion.** SpikingBrain-7B/76B (Sept 2025-2026), 100x speedup on long contexts, 69% sparsity. SpikeLLM, SpikingLLM. Real, working, peer-reviewed.

**Why rejected for Calibra.** SpikingBrain converts existing transformers (Qwen2.5-7B-base) into spiking versions; it's a conversion technique, not a fundamentally new architecture trained from scratch. The "small brain-inspired model trained from scratch" gap is BriLLM (one serious group at GPT-1 perf) — open territory but extraordinarily hard.

**Filed as.** A vertical wedge if Calibra ever pivots to deploying brain-inspired models on edge devices ($50 hardware, 5 watts, offline LLM). Not Calibra-the-memory-layer.

## A.4 Neuromorphic chips

**The discussion.** Intel Loihi 2, IBM TrueNorth, BrainScaleS, SpiNNaker. Eshraghian's first-LLM-on-Loihi-2 (April 2025).

**Why rejected.** Hardware co-design requires either a hardware partner (Intel, BrainChip) or your own foundry relationship — typically $10M+ to start. Wrong scale for a solo founder.

## A.5 Wetware / organoid intelligence

**The discussion.** Cortical Labs CL1 (March 2025), FinalSpark API. Real biological neurons grown on silicon, addressable via API.

**Why rejected.** Frontier curiosity, not buildable yet. "Almost certainly won't be the foundation of AGI but might be how we study what biological intelligence actually does at scale." Filed as: be a person curious about it for when the substrate matures, not someone building on it now.

## A.6 Photosynthesis-inspired quantum biology

**The discussion.** 2007 Berkeley result on long-lived quantum coherence in photosynthetic complexes.

**Why rejected.** 2022-2026 follow-up papers show those coherences are too short-lived to have functional significance — they're vibrational, not electronic. Even if photosynthesis were fully quantum, it doesn't transfer to AI on classical hardware.

## A.7 Tier 1 OMNIX (developer IDE at $49-149/dev/mo)

**The discussion.** Original OMNIX vision had three pricing tiers. Developer IDE was Tier 1.

**Why rejected.** Cursor + Claude Code + Copilot own the "in your IDE catching bugs" wedge. Developers don't buy compliance receipts; they buy speed. The Tier 1 framing pulls OMNIX into a category where it loses. Cut entirely.

**What replaced it.** OMNIX as a free open-source CLI + MCP server, with the commercial business focused on Tiers 2 (legacy migration) and 3 (Compliance Vault) sold to CISOs.

## A.8 Full Palantir-style ontology refactor (eager version)

**The discussion.** An ontology layer that types every belief and edge, with semantic relationships ("is_a," "part_of," "uses") instead of just edge weights.

**Why partially rejected.** The full refactor is 2-3 days of focused work and we wouldn't see the payoff until SmolLM2 / LLM ingestion is wired in.

**What's actually happening.** A *minimal* ontology (Option B — 1 day work) is on the Phase 5.x track: just add `belief_type` and `link_type` strings to existing classes. Don't refactor everything. Lightweight foundation, not full Palantir. Full ontology gets revisited in Phase 6+ when we know what reasoning failures actually need it.

---

# APPENDIX B — Open questions

Questions where there isn't a clear answer yet. Not blocking, but worth tracking.

## B.1 The training algorithm for SNNs

If Layer 4's moonshot really wants to compete on edge devices, it eventually needs spiking — and the training algorithm for spiking models is unsolved. Backpropagation works on smooth differentiable functions; spikes are discrete. Surrogate gradients, ANN-to-SNN conversion, STDP — all worse than backprop on transformers. *Whoever cracks this owns the field.* Probably not us, but worth knowing the door exists.

## B.2 What is the right substrate for "thought"?

Tokens are a hack. The brain doesn't tokenize — it processes continuous spatiotemporal patterns. The right primitive for a brain-inspired model probably isn't "next token prediction" at all. Closer to "next world-state prediction" or "next spike pattern." Open research question.

## B.3 How does embodiment factor in?

The brain learned to think because it had a body interacting with the world. Disembodied LLMs have to learn from text describing the world. There's a real argument that genuine human-level reasoning requires embodied interaction. Calibra without embodiment may have a ceiling that no amount of memory architecture can break through.

## B.4 The sparsity + cryptographic signing intersection

You're uniquely positioned at this intersection because of AXIOM. Nobody is publishing "sign which neurons fired for each prediction → tamper-evident reasoning record" as research. Could be a paper, could be a patent, could be a feature of OMNIX/AXIOM. Not on Calibra's roadmap directly but worth keeping in mind.

## B.5 The "mushroom thing" — was there fungal computing in scope?

Honestly answered. The word "mushroom" was your shorthand for "every weird off-the-beaten-path frontier idea we've ever talked about." There was no fungal computing in the project knowledge. Adamatzky's mycelium computing research exists in the world but never came up in this project. Filing as: not in scope, not rejected, just never discussed.

## B.6 What's the right merge order for Layers 2 and 3?

Layer 2 (cognitive architecture) and Layer 3 (quantum-inspired) are roughly parallel paths. The order to attack them isn't obvious. A reasonable heuristic: do Layer 2.1 (multi-system memory) and 2.2 (consolidation) first because they unlock the most other capabilities; then Layer 3.1 (QuantumBelief) because it produces a measurable benchmark result; then the rest. But this could change based on what shipping reveals.

## B.7 When does a paper get written?

Someone has to publish this work for it to become "the alternative paradigm." A paper takes 1-3 months of focused writing on top of the research. The right time is probably after Layer 1 ships AND after the LoCoMo number anchors a real claim AND after at least one Layer 2 item ships (so the architecture has structure beyond memory). Aiming for ICLR 2027 deadline (October 2026 submission) is realistic if Layer 1 + 2.1 ship by August.

---

# Time horizons summary

| Layer | What ships | Realistic timeline |
|---|---|---|
| 0 | Foundation | Done |
| 1 | Calibrated memory layer + MCP + LoCoMo + OMNIX MVP | 4-8 weeks at current pace |
| 2 | Multi-system cognition, consolidation, curiosity, reference frames | 6-12 months |
| 3 | QuantumBelief, tensor compression, interference reasoning | 6-18 months (parallel with Layer 2) |
| 4 | AGI moonshot validation + paper | 2-5 years |

At your demonstrated velocity (5-10 phases/day, 6 phases shipped in 2 days), the timelines compress by maybe 30-50%. But Layer 2 and beyond hit research questions where velocity stops being the constraint.

---

# What changes about how we work after this document

Three things:

**1. Anything new gets classified into a layer.** New idea comes up — does it extend Layer 0/1 (we ship it now), Layer 2 (we add to the cognitive architecture roadmap), Layer 3 (we add to the quantum-inspired list), Layer 4 (we file under "thesis-relevant"), or Appendix A (we reject explicitly with reasoning)? Reduces drift.

**2. The "what does Calibra become" question has one canonical answer.** This document. When you ask it again, I point here, then ask which layer you want to dig into. No more partial summaries.

**3. The five-idea framework gets taken seriously.** Each of the five (self-modeling, dreams, ignorance-aware, brain-teaches-LLM, theory-of-mind) is now mapped to a Layer 2 component. Not rhetoric — concrete plans.

---

```
SHIPPED  · 448 tests · Layer 0 done
RUNNING  · Phase 6.0/6.0c/6.1/6.2 · Layer 1 in flight
DESIGNED · Cognitive architecture · Layer 2 ready when Layer 1 lands
AGREED   · Quantum-inspired classical · Layer 3 documented
THESIS   · Brain beats trillion-param · Layer 4 is why
```

— Claude, May 4, 2026
