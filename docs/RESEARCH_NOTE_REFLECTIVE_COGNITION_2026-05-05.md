# Research Note — Reflective Cognition (Phases 5.24–5.27)

**Date:** 2026-05-05  
**Branch:** `active-inference`  
**Baseline:** `b64e466` (pytest collection **703** in this workspace at run time)  
**Final:** **740** tests (`pytest`, `CALIBRA_DRAIN_DISABLED=1`)

This note is a post-hoc architectural summary of the shipped “reflective cognition” burst: interference-weighted parallel hypotheses (curiosity layer) composed with a meta-calibration layer (beliefs about calibration reliability), exposed as a single `reflective_query()` API, plus roadmap reconciliation.

---

## What shipped (architecture)

### Layer A — Interference reasoning orchestrator (Phase 5.24)

**Files:** `brain/curiosity/interference_reasoner.py`, exports in `brain/curiosity/__init__.py`

**Mechanism:**
- Detect `OpenCategoricalBelief` **top-2 contention** via normalized posterior mass gap (`detect_contention`).
- For contending labels, derive deterministic phases via `derive_phase(time_s, context|belief|label)` and interpret magnitudes as posterior masses.
- Classify pairwise interference (`classify_interference`) and modulate a weighted EIG-style score (constructive amplifies, destructive dampens; orthogonal neutral in the multiplier path).

**Cognitive framing citations:**
- Busemeyer & Bruza — quantum models of cognition/decision (Hilbert-space representations; interference as a descriptive tool).
- Pothos & Busemeyer — review of quantum cognition (interference / order effects as modeling primitives).

### Layer B — Meta-cognition layer (Phase 5.25)

**Files:** `brain/metacognition/*`

**Mechanism:**
- `MetaBelief` stores a track of calibration calls as `MetaPredictionRecord(timestamp, state, confidence, outcome)`.
- `meta_query()` runs ordinary `calibrated_query()`, appends a pending record, computes `meta_reliability` from resolved outcomes vs predicted calibration states, and forms `meta_confidence = base.confidence × meta_reliability` with a short-track UNKNOWN gate.
- Persistence: JSON `MetaStore` (atomic replace). Networks can override via `net.metacognition_store = MetaStore(path)` (optional attribute).

**Meta-confidence / second-order judgment citations (themes, not line-by-line implementations):**
- Kepecs & Mainen — neural correlates of uncertainty and decision confidence (confidence as a control signal).
- Lak et al. — subjective confidence as a meta-cognitive quantity distinct from raw perceptual sensitivity.
- Cleeremans — consciousness/metacognition framing (explicit meta-level monitoring loops).

### Layer C — Reflective query composition (Phase 5.26)

**Files:** `brain/metacognition/reflective.py`, exports in `brain/metacognition/__init__.py`

**Mechanism:**
- `reflective_query()` composes:
  1. base calibration (`calibrated_query`)
  2. meta calibration (`meta_query`)
  3. optional interference reasoning **only if** `detect_contention(belief)` is non-None (prevents “high-confidenceOpenCategorical” from accidentally running interference on non-contended hypotheses).

**Interference modulation rule (as shipped):**
- constructive → `reflective_confidence = min(1.0, meta_confidence × 1.10)`
- destructive → `reflective_confidence = meta_confidence × 0.50`
- orthogonal / neither → no multiplier change

### Supporting fix needed for coherent calibration on OpenCategorical beliefs

To make `reflective_query()` usable on `OpenCategoricalBelief` inside the network, Phase 5.26 also extended:
- `calibrated_query()` with an OpenCategorical path (`brain/core/calibration.py`)
- `belief_free_energy_proper()` with an OpenCategorical Dirichlet-complexity approximation (`brain/core/inference.py`)

This is **not** claiming textbook variational free energy is now “fully correct” for open-clustered Dirichlet processes — it’s a pragmatic extension consistent with the repo’s existing free-energy scaffolding.

---

## Commits + test deltas

| Phase | Commit | Δ tests | Notes |
|---|---:|---:|---|
| 5.24 | `9e9d634` | +12 → **715** | interference orchestrator + tests |
| 5.25 | `e75a724` | +15 → **730** | meta package + tests |
| 5.26 | `9aae36a` | +10 → **740** | reflective composition + OpenCategorical calibration/F |
| 5.27 | `94ca86b` | +0 | docs: roadmap + lab notebook + spec file |

**Co-author trailer verification:** `git log -1 --pretty=full <hash> | grep -i co-author` → none for the four hashes above.

---

## Literature check — is “interference-as-meta-confidence” published?

**Claim discipline:** This composition is best treated as an **engineering hypothesis** until benchmarked.

What we *did* find in a short 2025–2026 skim:
- **Operational noncommutativity in sequential metacognitive judgments** (Torres Alegre & Mora Jiménez, arXiv:2604.04938): formalizes order effects / non-commutative structure in sequential meta-judgments (explicitly *not* claiming quantum physics substrates).
- **Metacognition framed via information-theoretic uncertainty reduction** (“Bits of confidence…”, Psychonomic Bulletin & Review, 2025): sharpens how meta-level confidence should relate to uncertainty signals — adjacent philosophically, not the same mechanism.

What we *did not* find (in this short search): a clean paper identity that maps **quantum-like interference classification among parallel hypotheses** directly onto **calibration meta-confidence** in the specific multiplicative form shipped here.

**Bottom line:** the repo now contains a **test-defined** composition suitable for experimentation; it should not be cited as established cognitive theory without empirical evaluation.

---

## Limitations (honest)

- **OpenCategorical substrate mismatch:** True `OpenCategoricalBelief` depends on embedding clustering in real usage; tests often construct canonicals directly for determinism. Interference orchestration is only as faithful as the categorical posterior masses it sees.
- **Meta reliability model is minimal:** Outcome taxonomy is coarse (`confirmed/contradicted/pending`) and the “correctness” mapping for UNCERTAIN is permissive by design (any resolved outcome counts as informative).
- **Reflective state thresholds are heuristic mirrors** of calibration bands; they are not tuned on external benchmarks here.
- **Free energy for OpenCategorical** uses a symmetric Dirichlet prior over *currently active* canonicals — a placeholder, not a full nonparametric open-class prior.

---

## Outstanding roadmap work (what remains “real Layer 2/3”)

Still not claimed as done by these phases:
- Full **parallel LLM hypotheses** per contender + interference across model outputs (roadmap §3.3 narrative).
- Modular **brain-region** separation for meta-cognition (roadmap §2.8 “prefrontal” framing) beyond a Python package boundary.
- Empirical **benchmark** proving reflective modulation improves calibration metrics (LoCoMo-like or bespoke).

---

## Ops notes (for future agents)

- Cursor injected `Co-authored-by:` trailers into commits unless commit messages were amended via `GIT_EDITOR` stripping — verify with `git log -1 --pretty=full`.
- Calibra `recall()` did not surface strong project-local hits for this burst in the snippet returned; lessons are primarily in shipped code + `observe_text` queues.
