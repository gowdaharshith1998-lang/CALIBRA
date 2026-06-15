# RESEARCH NOTE — Path D / Layer 3 (2026-05-05)

Scope: **read-only audit** of what actually shipped for Calibra Path D “Layer 3” across **Phase 5.19–5.23** in `/home/harsh/brain-experiments`.

## 1) What shipped (git commits)

### Observed Layer 3 commits in `main` history

Layer 3 changes in the tracked tree are attributable to **6** commits.

- **87f6d839b169b729cf58a4de0ec9ce694dc946e7** — `Phase 5.19: Layer 3 quantum-classical design doc`
- **e9a52e49ca5ce6ca45b0f9902974414d35e3d74f** — `Phase 5.20: add phase-encoded belief + interference`
- **4e22b7598e4bb23354e18f912f9540c0715c27e7** — `Phase 5.21: add TDA persistence + unknown-structure signal`
- **20985e5ab761b486c60b6195476f51a0f29f1887** — `Phase 5.23: add TT-SVD tensor-train compression`
- **e21f3321a7b4bf7710be40a07490d8e25e0524bf** — `Phase 5.22: amplitude-based QuantumBelief`
- **a3b395a67c47d1ac2b05fdf1bb67f37c80fdb9ee** — `Phase 5.22: fix QuantumBelief test imports`

### Trailer / attribution audit (commit message bodies)

Checked commit bodies for disallowed markers (case-insensitive substring scan for `Co-Authored-By`, `Generated-by`, `Generated with`, `RuFlo` variants, etc.). Result:

- **No Co-Authored-By trailers**
- **No generated-with/generated-by trailers**

## 2) Tests added (approx counts + locations)

### Files added in the Layer 3 commits

- `brain/quantum/phase_belief/tests/test_phase_belief.py`
  - **~13 tests** (counted by `def test_` occurrences)
- `brain/topology/tests/test_topology.py`
  - **~11 tests** (counted by `def test_` occurrences)
- `brain/quantum/amplitude_belief/tests/test_quantum_belief.py`
  - **~12 tests** (counted by `def test_` occurrences)
- `brain/quantum/tensor/tests/test_tt.py`
  - **~9 tests** (counted by `def test_` occurrences)

Approx total tests added by these Layer 3 commits: **~45**.

Note: target mentioned as **44**; the observed Layer 3 tracked delta is **~45** (depending on exact counting conventions).

## 3) “Four primitives” status (design vs tracked implementation)

The design document (`docs/LAYER_3_DESIGN.md`) specifies **four optional primitives**. In tracked code, only **two** are implemented and tested.

### 3.1 Phase-encoded beliefs (implemented, tested)

- **Where**: `brain/quantum/phase_belief/`
- **Core types / ops**:
  - `PhaseEncodedBelief` (amplitude + cached polar form) — invariants enforced
  - deterministic `derive_phase(...)` for stable phase assignment
  - `classify_interference(...)` / `combine_amplitudes(...)` for constructive/destructive/orthogonal cases
- **What it verifies**:
  - phase wrapping stability
  - polar invariants (`abs(amplitude)` and `arg(amplitude)`)
  - interference mode classification on controlled deltas
  - combination behavior (hedge on destructive, keep-both on orthogonal)

### 3.2 TDA UNKNOWN detection (implemented, tested)

- **Where**: `brain/topology/`
- **Core ops**:
  - `compute_persistence(...)` for H0/H1 Vietoris–Rips persistence
    - **Gudhi-first**, with a NumPy Z2 column-reduction fallback (toy scale)
  - `measure_unknown(...)` producing `UnknownStatus` and a `TopologicalUnknownReport`
- **What it verifies**:
  - persistence diagrams match toy topologies (via unit tests)
  - `UNKNOWN_STRUCTURAL` triggers when a persistent 1-cycle exists above threshold

### 3.3 QuantumBelief prototype (design-only; not in tracked code)

### 3.3 QuantumBelief prototype (implemented, tested)

- **Where**: `brain/quantum/amplitude_belief/`
- **Core ops**:
  - `QuantumBelief` complex state vector with Born-rule measurement
  - `unitary_update(...)` implementing a minimal subspace rotation update with \(L^2\) norm preservation checks
  - bridge helpers `from_probabilities(...)` / `to_probabilities(...)` using sqrt-amplitudes and Born rule
- **What it verifies**:
  - L2 normalization at construction and post-update
  - Born-rule probabilities sum to 1 and are non-negative
  - evidence strength 0 is identity-ish; novelty expansion preserves normalization

### 3.4 Tensor network compression (design-only; not in tracked code)

### 3.4 Tensor network compression (implemented, tested)

- **Where**: `brain/quantum/tensor/`
- **Core ops**:
  - TT/MPS-style tensor-train compression via TT-SVD (numpy implementation; quimb optional)
  - reconstruction + error measurement utilities
- **What it verifies**:
  - reconstruction error bounded on toy tensors
  - increasing bond dimension improves reconstruction (toy regimes)

### Important note on untracked prototypes

Resolved: `brain/quantum/amplitude_belief/` and `brain/quantum/tensor/` are now present in git history and covered by tests.

## 4) Citation coverage check (docstrings)

### Citation hub

- `docs/LAYER_3_REFERENCES.md` exists and lists canonical sources for:
  - quantum cognition (Busemeyer & Bruza; Pothos & Busemeyer; Aerts)
  - TDA (Carlsson; Edelsbrunner & Harer)
  - tensor networks (Orús; Schollwöck; Stoudenmire & Schwab)

### Module-level docstring citations present (tracked Layer 3 code)

Spot-checked the new Layer 3 modules; each includes a top-level docstring with **plain-text citations**:

- `brain/quantum/phase_belief/belief.py`
- `brain/quantum/phase_belief/interference.py`
- `brain/quantum/phase_belief/phase_derivation.py`
- `brain/topology/persistence.py`
- `brain/topology/unknown.py`

Result: **citation requirement satisfied for the tracked Layer 3 modules shipped in 5.20–5.21**, and the design doc explicitly reiterates “citations everywhere.”

## 5) Calibra “accumulated lessons” recall (local Python fallback)

Command executed (local Python build-tools fallback):

```bash
python - <<'PY'
from brain.mcp.server import build_tools
print(build_tools().recall(topic='Layer 3 quantum-classical lessons', limit=12, include_global=True))
print(build_tools().recall(topic='phase encoded TDA quantum belief tensor', limit=12, include_global=True))
PY
```

### Observations

- Both queries returned **very low-signal matches** (generic “*_is_a” beliefs), with low similarity and near-zero combined scores.
- Interpretation: either (a) Layer 3 lessons have not been explicitly stored as beliefs, (b) embeddings/topics aren’t well-aligned yet, or (c) the memory base is sparse for these exact prompts.

Actionable takeaway: Phase 6.10 should include a **deliberate memory seeding pass** that stores the Layer 3 lessons and verification invariants in Calibra as crisp, queryable beliefs (and/or stronger topic routing).

## 6) Outstanding research questions deferred to Phase 6.10

These are explicitly “next-phase” items consistent with the design doc’s “performance deferred to Phase 6.10” stance and the missing 5.22/5.23 landing.

- **Finish the two missing primitives**:
  - Implement and test `QuantumBelief` (unitary evolution, Born-rule measurement, categorical bridge).
  - Implement and test tensor-network compression (TT-SVD/MPS) with bounded reconstruction error tests and monotonicity expectations vs bond dimension.
- **Integration design**:
  - Decide whether Layer 3 primitives remain tool-only APIs or become optional augmentations in existing recall/query flows.
  - Define stable schemas for saving/loading phase/topology artifacts (if persistence is needed).
- **Threshold calibration**:
  - Empirically tune `known_distance`, `uncertain_distance`, and `cycle_persistence_threshold` against real embedding distributions.
- **Backend strategy**:
  - Gudhi/quimb optional dependency strategy (installation, fallbacks, reproducibility).
  - Ensure fallback algorithms remain correct under all supported toy regimes and fail loudly outside scope.
- **Benchmarking**:
  - Establish measurable deltas vs Layer 1/2 on contradiction regimes, unknownness detection, and compression effectiveness (not just toy correctness).

## 7) Position paper outline (Stanford MACI anchor)

Working title: **“Quantum-Inspired Classical Primitives for Calibrated Belief Systems”** (Stanford MACI-style applied ML + systems paper).

- **Abstract**: Why classical Bayes is correct-but-insufficient for (i) contextual contradictions, (ii) measured unknownness, (iii) joint structure scaling; propose 4 opt-in primitives with verification-first methodology.
- **1. Introduction**: Motivation from LLM belief maintenance and calibrated recall; define “quantum-inspired classical” operationally.
- **2. Background**:
  - Quantum cognition basics (amplitudes, phase, interference)
  - Persistent homology for structural holes
  - Tensor trains / MPS for compressing structured distributions
- **3. System context (Calibra)**: Where Layer 3 plugs in; invariants and non-negotiable constraints.
- **4. Primitive 1 — Phase-encoded beliefs**:
  - math, interference modes, deterministic phase derivation
  - verification suite and failure modes
- **5. Primitive 2 — Topological UNKNOWN**:
  - persistence computation (Gudhi-first + fallback)
  - UNKNOWN_STRUCTURAL semantics
  - verification suite and failure modes
- **6. Primitive 3 — QuantumBelief (planned)**: unitary updates + Born-rule measurement + bridges (status + roadmap).
- **7. Primitive 4 — Tensor compression (planned)**: TT-SVD / MPS, bond dimension tradeoffs (status + roadmap).
- **8. Evaluation plan (Phase 6.10)**:
  - tasks, metrics, ablations, reproducibility constraints
- **9. Discussion**:
  - what “works” without quantum hardware
  - limitations and misinterpretation risks (“not quantum supremacy”)
  - when primitives should *not* be used
- **10. Related Work**: cognitive quantum models, TDA in ML, tensor networks in ML, uncertainty quantification in LLM systems.
- **11. Conclusion**: verification-first research primitives as modular upgrades to belief systems.

---

## Appendix: File inventory for shipped Layer 3 commits

### Phase 5.19 (docs only)

- `docs/LAYER_3_DESIGN.md`
- `docs/LAYER_3_REFERENCES.md`
- `MASTER_ROADMAP.md` (small update)

### Phase 5.20 (phase belief)

- `brain/quantum/phase_belief/belief.py`
- `brain/quantum/phase_belief/interference.py`
- `brain/quantum/phase_belief/phase_derivation.py`
- tests: `brain/quantum/phase_belief/tests/*`

### Phase 5.21 (topology)

- `brain/topology/persistence.py`
- `brain/topology/unknown.py`
- tests: `brain/topology/tests/test_topology.py`

