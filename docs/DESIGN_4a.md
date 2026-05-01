# DESIGN: Phase 4a — Hybrid Belief Network Growth

**Status:** Proposed (not yet implemented)
**Author:** Claude session 2026-05-01
**Supersedes:** Phase 4 plan in LAB_NOTEBOOK.md (which proposed AXIOM-faithful stick-breaking)
**Decision:** Minimal hybrid (Layers 2 + 3 + 5). Layers 1 + 4 deferred to Phase 5.

---

## 1. The problem 4a needs to solve

Right now `build_test_network()` hand-authors 30 beliefs at startup. The network can update existing beliefs but cannot grow. After 4a, the network must be able to:

1. Receive a new observation `(name_hint, value)`
2. Decide whether it matches an existing belief or warrants a new one
3. Update the matched belief OR spawn a new one
4. Report what happened back to the caller

This is the leap from "Bayesian belief store" to "Bayesian belief learner."

**Out of scope for 4a:** ingesting natural-language text (that's Phase 5),
handling contradictions / soft deprecation (Phase 5), Bayesian Model Reduction
for periodic merging (that's Phase 4b).

---

## 2. Why a hybrid

Five distinct architectural families exist for "grow a structured belief
system from streaming observations." Each solves a different sub-problem
well. None is a complete fit for Calibra alone. The hybrid composes the
best layer from each family.

### 2.1 The five families considered

#### Family A — Bayesian mixture model (AXIOM, VBGS, classical DP)

Represent the world as a mixture of components (Gaussians, Dirichlets).
Grow by adding components when surprise exceeds threshold. Prune by
Bayesian Model Reduction.

- **Reference:** AXIOM (Heins et al., May 2025, arXiv:2505.24784);
  VBGS (Verbelen et al., Oct 2024 / ICLR 2025, arXiv:2410.03592)
- **Strength:** Principled uncertainty, closed-form conjugate updates,
  biologically plausible (matches active inference).
- **Weakness:** "Everything is a mixture component" framing is awkward
  for symbolic conversational data. Most utterances aren't draws from a
  continuous distribution — they're propositions about specific entities.
- **Verdict:** Use for the *update* step only (Layer 3), not the routing.

#### Family B — Knowledge graph with LLM extraction (DIAL-KG)

LLM extracts (subject, predicate, object) triples or events from text.
Three-stage cycle: Dual-Track Extraction → Governance Adjudication →
Schema Evolution. Soft deprecation marks contradicted facts as
`Deprecated` rather than deleting them.

- **Reference:** DIAL-KG (Bao et al., March 2026, arXiv:2603.20059)
  — full PDF in `docs/papers/dial_kg_2603_20059.pdf`
- **Strength:** Designed for exactly the streaming-text-to-structure
  problem. Production-validated (98% precision on streaming updates).
- **Weakness:** Calibra's calibrated uncertainty (KNOW/UNCERTAIN/UNKNOWN
  with free energy) doesn't naturally fit a triple-store. Would lose
  the Bayesian-update-rules core.
- **Verdict:** Use the extraction (Layer 1) and governance (Layer 4)
  patterns, but keep them as STUBS in 4a — implement properly in Phase 5.

#### Family C — Embedding-space belief representation

Every belief is a vector in embedding space. Adding a belief = adding a
vector. Belief similarity = cosine distance. Naturally relational
(belief network becomes a graph in embedding space).

- **Reference:** Kwak & An, Aug 2025, arXiv:2408.07237 (modeling human
  beliefs in semantic embedding space).
- **Strength:** Composes with infrastructure Calibra already has
  (sentence-transformers/all-MiniLM-L6-v2 from Phase 3b.1). Handles
  open-vocabulary for free. Belief-belief relations come naturally from
  the geometry.
- **Weakness:** Loses explicit Gaussian/Dirichlet probabilistic semantics
  if used alone. Confidence becomes "distance from prior" not "posterior
  precision."
- **Verdict:** Use for the *routing* step (Layer 2). This is the family
  that fits Calibra's existing infrastructure best.

#### Family D — Bayesian Mixture-of-Experts

Treat MoE LLM expert routing as Bayesian inference. Improves calibration
of LLM outputs.

- **Reference:** Bayesian-MoE (Sept-Nov 2025, arXiv:2509.23830,
  arXiv:2511.08968)
- **Strength:** Uses architecture LLMs already have.
- **Weakness:** Requires MoE-architecture LLM. Phi-4 is dense, not MoE.
  Not applicable without changing models.
- **Verdict:** Out of scope. Revisit if Calibra ever switches to an MoE
  base model.

#### Family E — Bayesian RAG / probabilistic retrieval

Add uncertainty quantification to retrieval. Score by `S = μ - λσ`
(semantic relevance minus uncertainty).

- **Reference:** Ngartera et al., Jan 2026, doi:10.3389/frai.2025.1668172
- **Strength:** Concrete two-line formula. Drops into existing
  BeliefRetriever directly.
- **Weakness:** Doesn't address structure learning at all — purely a
  retrieval upgrade.
- **Verdict:** Use for the *retrieval scoring* step (Layer 5). Trivial
  to add, real win for query quality.

### 2.2 The architectural insight

Each family was designed to solve "the whole problem" from its own angle.
But they don't actually conflict — they operate at different layers of
what an observe-then-query system needs to do. A coherent system uses
each family for what it's actually good at:

| Layer | Job | Family | Status in 4a |
|---|---|---|---|
| 1 | Extract candidates from text | B (DIAL-KG) | STUB |
| 2 | Route candidate to existing or new belief | C (embedding) | IMPLEMENT |
| 3 | Update belief parameters | A (VBGS conjugate) | IMPLEMENT |
| 4 | Check contradiction / deprecation | B (DIAL-KG) | STUB |
| 5 | Score retrieval results by uncertainty | E (Bayesian RAG) | IMPLEMENT |

Layer 1 stub: API takes `(name_hint, value)` directly. Phase 5 adds an
upstream `extract_candidates(text)` that produces these.

Layer 4 stub: All routes that say "spawn new" succeed. Phase 5 adds the
contradiction check that might say "no, this contradicts existing belief
X — deprecate X first."

---

## 3. The 4a architecture

### 3.1 Public API

```python
network.observe(name_hint: str, value: float | str) -> ObservationResult
```

Returns:

```python
@dataclass
class ObservationResult:
    belief_name: str         # which belief absorbed this observation
    action: ObservationAction # UPDATE_EXISTING | SPAWN_RELATED | SPAWN_ISOLATED
    related_to: str | None   # if SPAWN_RELATED, name of nearest existing belief
    surprise: float          # surprise of this observation under chosen belief
    similarity: float        # cosine similarity to nearest existing belief
```

### 3.2 The observe() flow (orchestration)

```
1. candidate = ObservationCandidate(name_hint, value)
   # Layer 1 stub: just wraps the input

2. routing = route(candidate, network)
   # Layer 2: embedding-space decision

3. governance = check_contradiction(routing, network)
   # Layer 4 stub: always returns ACCEPT

4. result = apply_update(routing.target_belief, value)
   # Layer 3: VBGS-style NIW for numeric, Dirichlet for categorical,
   # or spawn new belief if routing.action != UPDATE_EXISTING

5. return ObservationResult(...)
```

### 3.3 Layer 2 — Routing (the core new logic)

```
def route(candidate, network) -> RoutingDecision:
    # Embed the candidate (name_hint + str(value))
    candidate_embedding = embed(candidate.name_hint + " " + str(candidate.value))

    # Find nearest existing belief by cosine similarity
    nearest, similarity = network.find_nearest_belief(candidate_embedding)

    # Three-way decision based on similarity thresholds
    if similarity >= MERGE_THRESHOLD:        # default 0.85
        return UPDATE_EXISTING(target=nearest, similarity=similarity)
    elif similarity >= RELATION_THRESHOLD:   # default 0.55
        return SPAWN_RELATED(related_to=nearest, similarity=similarity)
    else:
        return SPAWN_ISOLATED(similarity=similarity)
```

Two thresholds, both exposed as parameters on `HierarchicalNetwork`:

- `merge_threshold` (default 0.85): cosine similarity above which an
  observation updates an existing belief rather than spawning a new one.
- `relation_threshold` (default 0.55): cosine similarity above which a
  spawned belief is recorded as related to its nearest neighbor.

These defaults are starting guesses. Tune empirically in 4b/4c with real
data. Document the empirical-tuning intent rather than pretending to know
the right values now.

### 3.4 Layer 3 — Updating (better Bayesian update rules)

Three update paths based on belief type:

**Numeric (Gaussian belief), VBGS-style NIW conjugate update:**

Current Calibra uses simple Gaussian-Gaussian updates that track precision
but not uncertainty over precision. VBGS-style upgrades this to
Normal-Inverse-Wishart (1D case: Normal-Inverse-Gamma) which tracks
uncertainty over both mean AND variance.

Default hyperparameters (uninformative priors):
- κ₀ = 1   (one pseudo-observation worth of confidence in prior mean)
- ν₀ = 3   (minimal Inverse-Gamma degrees of freedom for 1D)
- μ₀ = 0   (prior mean centered at zero)
- σ₀² = 1  (prior variance scale)

Reference: VBGS paper (arXiv:2410.03592), section on closed-form CAVI
updates for Normal-Inverse-Wishart conjugate prior.

**Fixed-categorical (CategoricalBelief), existing Dirichlet update:**

Already correct in current Calibra. No change for 4a.

**Open-categorical (NEW belief type for 4a), embedding-clustered counts:**

Store observed values as embeddings with counts. New value: if cosine
similarity to existing value >= `value_match_threshold` (default 0.80),
increment count. Else add as new value with count 1. Confidence =
top_count / total_observations.

This is the simplest workable approach — explicitly NOT Pitman-Yor or
hierarchical Dirichlet processes. Those were the wrong path (foundational
math from 2006-2010, not current best practice). Field has shifted to
embedding-based clustering for open-vocabulary problems in 2025-2026.

### 3.5 Layer 5 — Retrieval scoring (Bayesian RAG drop-in)

Existing `BeliefRetriever.find_relevant_beliefs(query, k)` returns the
top-k beliefs by cosine similarity to the query embedding.

Upgrade to score by `S = μ - λσ` where:
- μ = cosine similarity (relevance signal, what we already compute)
- σ = retrieval uncertainty (1 - similarity to second-nearest-neighbor,
  as a proxy for "how confidently is this the right match?")
- λ = uncertainty penalty weight (default 0.3, exposed as parameter)

Beliefs with high relevance and low ambiguity (clearly the best match)
score highest. Beliefs that are sort-of-similar to many things get
penalized.

Reference: Bayesian RAG paper (Ngartera et al., Jan 2026).

---

## 4. Why this is the right scope (not too small, not too big)

### 4.1 Why not just AXIOM stick-breaking (smaller scope)

AXIOM's mixture-component framing is fundamentally for visual scenes
(objects = components). Calibra's data is symbolic propositions about
specific entities. Forcing every belief into the mixture-component
framing was the original Phase 4a plan and it was the wrong abstraction.
Embedding-space routing is the right abstraction for symbolic data.

### 4.2 Why not full DIAL-KG (bigger scope)

DIAL-KG's Layers 1 (LLM extraction) and 4 (governance) are real wins but
each adds:
- LLM dependency to `observe()` — currently free, would become a Phi-4
  call per observation
- Significant complexity (~400 additional lines for full LLM extraction
  with prompt engineering and parsing)
- New failure modes (extraction can hallucinate, governance can
  incorrectly deprecate)

Better to ship 4a without these and add them as Phase 5 once we have
empirical data on whether they're needed. The stub interfaces preserve
the option without committing the cost.

### 4.3 Why include Layer 5 (Bayesian RAG) when it's not strictly needed

Two-line formula (`S = μ - λσ`), drops into existing BeliefRetriever
without any structural changes, immediately improves retrieval quality
on ambiguous queries. It would be silly to leave it for later when it
costs ~20 lines.

---

## 5. Implementation plan

Three sub-phases inside 4a, each independently testable:

**4a.1 — Layer 2 (routing) + minimal Layer 3 (numeric update only)**
- New file: `brain/core/observe.py` (~150 lines)
- New file: `brain/core/routing.py` (~80 lines)
- Modifications to `HierarchicalNetwork`: add `observe()` method,
  `find_nearest_belief()` helper, `merge_threshold` /
  `relation_threshold` parameters
- New tests: `brain/tests/test_observe.py` (~150 lines)
- Estimate: 2-3 hours

**4a.2 — Layer 3 full (NIW upgrade for numeric, open-categorical)**
- New file: `brain/core/open_categorical.py` (~80 lines)
- Modifications to `Belief`: add NIW posterior tracking
- New tests for both: ~100 lines
- Estimate: 2 hours

**4a.3 — Layer 5 (Bayesian RAG retrieval scoring)**
- Modifications to `BeliefRetriever`: add `score_with_uncertainty()`
- New tests: ~50 lines
- Estimate: 30 minutes

**Total: ~5 hours of focused work, ~600 lines including tests.**

Layer 1 and Layer 4 stubs are ~20 lines combined — just the dataclasses
and passthrough functions so the orchestration in `observe()` has the
right shape for Phase 5 to fill in.

---

## 6. Success criteria for 4a

A test that demonstrates the architectural win:

```python
def test_observe_grows_network_from_observations():
    network = HierarchicalNetwork()  # starts empty

    network.observe("user_age", 30)              # spawns isolated
    network.observe("how old is user", 31)       # updates user_age
    network.observe("user_favorite_color", "blue")  # spawns isolated
    network.observe("user_likes_color_red", "red")  # spawns related

    assert "user_age" in network.beliefs
    # The semantically-similar second observation updated the first
    assert network.beliefs["user_age"].mu == pytest.approx(30.5, abs=0.5)
    # The color belief spawned, and the second color belief is related
    assert network.beliefs["user_favorite_color"]
    assert network.beliefs["user_likes_color_red"].related_to == "user_favorite_color"
```

If this test passes, the architectural goal of 4a is met: the network
grows itself from observations, semantic similarity routes related
observations to the same belief, and unrelated observations spawn
genuinely new beliefs.

---

## 7. Explicitly deferred to later phases

- **Phase 4b — Bayesian Model Reduction.** Periodic merging of similar
  beliefs (the cleanup step that complements eager spawning).
- **Phase 4c — Per-belief reliability tracking.** Outcome-based
  recalibration (the genuinely original metacognition contribution).
- **Phase 5 — DIAL-KG-style natural language ingestion.** Real
  implementation of Layers 1 (LLM extraction) and 4 (governance with
  soft deprecation). The stub interfaces in 4a preserve the API shape
  so Phase 5 is additive, not breaking.

---

## 8. References

- **AXIOM** (Heins et al., May 2025, arXiv:2505.24784) — original
  inspiration for stick-breaking expansion. We adopt its overall
  structure-learning intent but replace the mixture-component routing
  with embedding-space routing.
- **VBGS** (Verbelen et al., Oct 2024 / ICLR 2025, arXiv:2410.03592) —
  source for closed-form NIW conjugate updates used in Layer 3.
- **DIAL-KG** (Bao et al., March 2026, arXiv:2603.20059) — source for
  Layer 1 (extraction) and Layer 4 (governance) patterns. PDF stored
  in `docs/papers/dial_kg_2603_20059.pdf`.
- **Belief embedding space** (Kwak & An, Aug 2025, arXiv:2408.07237) —
  source for Layer 2 embedding-based routing approach.
- **Bayesian RAG** (Ngartera et al., Jan 2026,
  doi:10.3389/frai.2025.1668172) — source for Layer 5 `S = μ - λσ`
  retrieval scoring.

---

## 9. What changed from yesterday's plan

Yesterday's `LAB_NOTEBOOK.md` Phase 4 plan said: "Adopt AXIOM Algorithm 1
(stick-breaking expansion) and Algorithm 2 (BMR)." That plan was based
on incomplete research. Specifically:

1. Cited AXIOM (May 2025) without checking sister-paper VBGS (Oct 2024)
   which has better update rules.
2. Defaulted to mixture-model framing without considering that
   embedding-space routing fits Calibra's symbolic data better than
   Gaussian mixture components fit it.
3. Didn't account for DIAL-KG (March 2026) which is the production-
   validated approach for the streaming-text-to-structure problem
   Calibra is eventually going to face.
4. Cited Pitman-Yor (2006) and HDP (2010) as if current best practice
   for open-vocabulary handling — they're foundational math, the field
   has moved on to embedding-clustering.

This document supersedes that plan. The 4b (BMR) and 4c (reliability
tracking) parts of yesterday's plan stay valid and unchanged.

See `docs/RESEARCH_RULES.md` for the rules added to prevent this
research-failure mode in future sessions.
