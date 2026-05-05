# Path D — Calibra Layer 3 Quantum-Classical Spec

**Phases:** 5.19 design doc · 5.20 phase-encoded contradictions · 5.21 TDA UNKNOWN detection · 5.22 QuantumBelief prototype · 5.23 tensor network compression

**Goal:** Ship the genuinely novel Layer 3 architecture — quantum-inspired classical implementations that nobody else is building. This is the long-bet research lane that takes Calibra from "calibrated belief substrate" to "the canonical reference for quantum-cognitive memory layers."

**Branch:** `active-inference`
**Baseline:** 555 brain tests + 8 omnix tests = 563 passing
**Target:** ~620+ tests across 5 commits + design doc + research note
**Estimated wall-clock:** 14-22 hours of orchestrated execution
**IDE:** Cursor 3.0 with Ruflo + Calibra MCPs connected
**Skills active:** `/godmode-engineer-prompter` invoked at start of every phase
**Co-author trailer rule:** NEVER add. Verify after every commit.

**Honest framing:** these are research prototypes, not production-ready code. Tests verify the math is correct; whether they outperform classical Bayesian baselines on real benchmarks is its own question (Phase 6.10 cross-benchmark on Layer 3, deferred to a separate run).

---

## Orchestration shape — three waves

```
WAVE A (sequential, 1 agent, design first)
└── phase_5_19_layer_3_design  → docs/LAYER_3_DESIGN.md (NEW)

  ↓ design doc committed and pushed, lessons written to calibra

WAVE B (parallel, 2 agents, ZERO file overlap)
├── phase_5_20_phase_encoded     → brain/quantum/phase_belief/ (NEW)
└── phase_5_21_tda_unknown       → brain/topology/ (NEW)

  ↓ both commits pushed, lessons written

WAVE C (parallel, 2 agents, ZERO file overlap)
├── phase_5_22_quantum_belief    → brain/quantum/amplitude_belief/ (NEW)
└── phase_5_23_tensor_compress   → brain/quantum/tensor/ (NEW)

  ↓ both commits pushed

FINAL
└── reviewer  → read-only summary, queries calibra, generates research note
```

**Why these waves:**

- **Wave A sequential and first:** the design doc must exist before implementation phases. They reference it.
- **5.20 + 5.21 parallel:** disjoint NEW directories. 5.20 is `brain/quantum/phase_belief/`, 5.21 is `brain/topology/`. Both depend on the design doc.
- **5.22 + 5.23 parallel:** also disjoint. 5.22 is `brain/quantum/amplitude_belief/`, 5.23 is `brain/quantum/tensor/`. Conceptually distinct (quantum amplitudes vs tensor compression).

**Parallelism savings:** ~5-7 hours.

**Failure mode protection:** standard. If parallel sub-agents die, lead falls back.

---

## Hard rules

Standard. Plus an additional rule for this path:

13. **Mathematical correctness over performance.** These are research prototypes. Tests must verify the math is implemented correctly (e.g., unitary update preserves L2 norm, persistence diagram captures known holes). Performance benchmarking against classical Bayesian baselines is a SEPARATE phase (Phase 6.10) deferred to its own run. If a phase ships correct math but slow code, that's acceptable; document the performance characteristics and don't optimize prematurely.

14. **Cite every mathematical claim.** Each new module's docstring must cite the paper(s) the math comes from. Quantum cognition: Busemeyer & Bruza 2012, Pothos & Busemeyer 2022. TDA: Carlsson 2009, Edelsbrunner & Harer 2010. Tensor networks: Orús 2014, Schollwöck 2011.

---

# Phase 5.19 — Layer 3 design doc — WAVE A

## Problem statement

Before implementing 4 quantum-inspired modules, write the architectural design doc that explains the framework. This document becomes the reference for academic positioning and the substrate for the eventual paper draft.

## Document structure

`docs/LAYER_3_DESIGN.md`:

1. **Why quantum-inspired classical?** Classical Bayesian belief networks have known limitations: they collapse contradictions through averaging, they can't distinguish "uncertainty due to missing evidence" from "uncertainty due to fundamental ambiguity," they can't represent superposition states. Quantum-inspired classical implementations can address these without requiring quantum hardware.

2. **The four primitives:**
   - **Phase-encoded beliefs (Phase 5.20):** beliefs carry complex amplitudes `c = r·exp(iθ)`. Phase angle θ encodes WHY two beliefs contradict (sequential vs simultaneous vs orthogonal). Contradictions interfere rather than average.
   - **TDA UNKNOWN detection (Phase 5.21):** topological data analysis identifies "holes" in the belief graph where the brain has structural ignorance. UNKNOWN becomes a measured topological property, not a default empty-recall response.
   - **QuantumBelief prototype (Phase 5.22):** full complex-amplitude belief class with unitary update operators. Born-rule measurement collapses to classical probabilities when queried. Compatible with classical Calibra interface.
   - **Tensor network compression (Phase 5.23):** Matrix Product States (MPS) for efficient storage of joint belief distributions. Scales sub-exponentially with brain size.

3. **Citations and prior art:**
   - Quantum cognition: Busemeyer & Bruza (2012), Pothos & Busemeyer (2022)
   - Quantum-like Bayesian networks: Aerts et al. (2014, 2023)
   - TDA: Carlsson (2009), Edelsbrunner & Harer (2010)
   - Persistent homology in ML: Hofer et al. (2017), Carrière et al. (2020)
   - Tensor networks for ML: Stoudenmire & Schwab (2016), Orús (2014)

4. **What this is NOT:**
   - Not running on quantum hardware. Classical implementations only.
   - Not requiring quantum supremacy. Standard Python + numpy + scipy.
   - Not displacing classical Calibra. Layer 3 modules COMPLEMENT Layer 1/2; classical recall and quantum recall coexist.

5. **Research questions to be answered (deferred to Phase 6.10):**
   - Does phase-encoded contradiction handling improve LoCoMo or KalshiBench?
   - Does TDA UNKNOWN detection reduce hallucination on HaluEval vs simple empty-recall?
   - Does QuantumBelief outperform classical Categorical on epistemic benchmarks?
   - Does tensor network compression scale to 100K+ beliefs without quality loss?

6. **Stanford MACI alignment:** position Layer 3 as the "metacognitive monitoring" primitive Chang's framework requires. Calibra's Layer 1 already addresses calibration; Layer 3 deepens it with measured-not-defaulted UNKNOWN.

## Files

| File | Change |
|---|---|
| `docs/LAYER_3_DESIGN.md` | NEW — the design doc |
| `docs/LAYER_3_REFERENCES.md` | NEW — full citation list |
| `MASTER_ROADMAP.md` | Modify — link Layer 3 design doc |

## No new tests

This phase ships documentation, not code.

## Calibra write-back

```
calibra.observe_text("Phase 5.19 Layer 3 design doc shipped. 4 primitives:
phase-encoded contradictions, TDA UNKNOWN, QuantumBelief, tensor compression.
Citations: Busemeyer Bruza 2012, Pothos Busemeyer 2022, Carlsson 2009,
Edelsbrunner Harer 2010, Orús 2014, Aerts 2014, 2023. NOT on quantum
hardware — classical implementations. Substrate for ICLR paper draft.")
```

## Commit message

```
Phase 5.19: Layer 3 quantum-classical design doc

Design doc for 4 quantum-inspired classical primitives:
- Phase-encoded beliefs (5.20)
- TDA UNKNOWN detection (5.21)
- QuantumBelief prototype (5.22)
- Tensor network compression (5.23)

Citations span quantum cognition (Busemeyer/Bruza/Pothos), TDA (Carlsson/
Edelsbrunner-Harer), tensor networks (Orús, Schollwöck), quantum-like
Bayesian networks (Aerts et al.).

NOT on quantum hardware. Classical implementations only. Layer 3 modules
COMPLEMENT (not replace) classical Calibra.

Aligned with Stanford MACI framework as the deepened "metacognitive
monitoring" primitive.

No new tests. Doc-only phase.
```

---

# Phase 5.20 — Phase-encoded contradictions — WAVE B

## Problem statement

Calibra's logical filter (Phase 5.2) hedges contradictions at confidence × 0.5. This is the classical Bayesian average. It loses information about WHY two beliefs contradict.

Quantum reframe: each belief carries a complex amplitude `c = r·exp(iθ)` where `r` is a real reliability and `θ` is a phase angle. Two contradictory beliefs about "Hg located in" don't average — they interfere:

- **In-phase (θ₁ = θ₂):** Hg lived in both, sequentially. Reinforce both.
- **Out-of-phase (θ₁ = θ₂ + π):** Hg held both views simultaneously, incompatible. Destructive interference, both decay.
- **Orthogonal (θ₁ ⊥ θ₂):** different time periods, independent. Keep both at full weight.

Phase angles are derived from temporal proximity + entity context. The classical Bayesian network can't distinguish these three cases. The quantum-amplitude version can.

## Architectural decisions

**Schema:**

```python
@dataclass
class PhaseEncodedBelief:
    hint: str
    object: Any
    amplitude: complex          # r * exp(i*θ)
    reliability: float          # |amplitude|
    phase: float                # arg(amplitude), in radians
    temporal_anchor: datetime   # for phase derivation
    context_hash: str           # for orthogonality check
```

**Phase derivation:** phase angle is derived from:
- Temporal anchor: phase = `2π * (timestamp_seconds % P) / P` for some period P
- Context hash: hash entropy mod π for orthogonality assignment
- Documented as a starting heuristic; tunable in future phases.

**Interference computation:**

```python
def interfere(b1: PhaseEncodedBelief, b2: PhaseEncodedBelief) -> InterferenceResult:
    """
    Returns:
      - mode: "constructive" | "destructive" | "orthogonal"
      - combined_amplitude: complex
      - combined_reliability: float
      - phase_difference: float (radians)
    
    Algorithm:
      Δθ = b2.phase - b1.phase
      |cos(Δθ)| > 0.9: constructive (in-phase)
      |cos(Δθ)| < 0.1: orthogonal
      else: destructive (out-of-phase)
    
      For constructive: amplitude = b1.amplitude + b2.amplitude
      For destructive: amplitude = b1.amplitude * (1 - 0.5*|cos(Δθ)|)
                       (hedging proportional to phase opposition)
      For orthogonal: keep both, no merge
    """
```

**Integration with classical pipeline:** PhaseEncodedBelief is a NEW class alongside Belief/Categorical/OpenCategorical. The classical logical filter (Phase 5.2) is augmented to OPTIONALLY use phase-encoded interference when the source observations have temporal anchors.

**MCP tool:** `recall_phase_encoded(query)` — alternate to standard recall that returns phase information.

## Files

| File | Change |
|---|---|
| `brain/quantum/__init__.py` | NEW |
| `brain/quantum/phase_belief/__init__.py` | NEW |
| `brain/quantum/phase_belief/belief.py` | NEW — PhaseEncodedBelief class |
| `brain/quantum/phase_belief/interference.py` | NEW — interfere() function |
| `brain/quantum/phase_belief/phase_derivation.py` | NEW — temporal/context heuristics |
| `brain/mcp/tools.py` | Modified — add recall_phase_encoded tool |
| `brain/mcp/server.py` | Modified — register tool |
| `brain/tests/test_phase_encoded_belief.py` | NEW — 12 tests |

## Tests (12, target +12)

1. `test_phase_belief_amplitude_modulus_equals_reliability`
2. `test_phase_belief_arg_equals_phase`
3. `test_phase_derivation_temporal_period_consistent`
4. `test_phase_derivation_context_orthogonal_for_unrelated`
5. `test_interference_constructive_in_phase`
6. `test_interference_destructive_out_of_phase`
7. `test_interference_orthogonal_independent`
8. `test_interference_amplitude_combines_correctly`
9. `test_interference_destructive_hedges_amplitude`
10. `test_phase_belief_round_trip_serialization`
11. `test_recall_phase_encoded_returns_phase_info`
12. `test_phase_belief_complementary_to_classical_belief`

## Architectural escalations

- Phase derivation heuristic (period P) is a starting guess. If empirical testing in Phase 6.10 shows the heuristic fails, document and propose a learned phase derivation as a future phase.
- This is research code. Don't optimize for speed. Verify correctness.

## Calibra write-back

```
calibra.observe_text("Phase 5.20 phase-encoded contradictions. Beliefs carry
complex amplitudes c=r*exp(i*theta). Phase derivation: temporal anchor +
context hash. Interference: constructive (in-phase, reinforce), destructive
(out-of-phase, hedge), orthogonal (keep both). Classical contradiction filter
loses this information; quantum-encoded preserves it. NOT on quantum
hardware. Citation: Busemeyer Bruza 2012, Aerts 2014.")
```

## Commit message

```
Phase 5.20: phase-encoded contradiction handling

PhaseEncodedBelief class: c = r*exp(i*theta). Phase angle theta encodes WHY
two beliefs contradict (in-phase reinforce, out-of-phase destructively
interfere, orthogonal keep both).

Classical logical filter (Phase 5.2) hedges all contradictions at 0.5x —
information-lossy. Phase-encoded preserves the structure.

NOT on quantum hardware. Classical numpy implementation.

12 new tests verifying mathematical correctness (amplitude modulus,
interference modes, phase derivation).

Citations:
- Busemeyer JR, Bruza PD (2012). Quantum Models of Cognition and Decision.
- Aerts D et al. (2014). Quantum structure in cognition.
- Pothos EM, Busemeyer JR (2022). Quantum cognition. Annual Review of
  Psychology, 73, 749-778.
```

---

# Phase 5.21 — TDA UNKNOWN detection — WAVE B

## Problem statement

Today, Calibra returns "I don't know" when `recall(query)` returns no beliefs. This is a default response, not a measured one. The brain doesn't know whether it's ignorant because (a) the topic is genuinely unexplored or (b) the topic is in a structural blind spot.

Topological Data Analysis (TDA) computes persistence homology over the belief graph. Persistent "holes" in the topology represent regions where the brain has structural ignorance. UNKNOWN becomes a measured topological property: "this query falls in a persistent 1-cycle that the belief graph has never closed."

This is the third leg of KNOW/UNCERTAIN/UNKNOWN — UNKNOWN is now epistemically structured, not just empty.

## Architectural decisions

**Library choice:** use `gudhi` for persistence homology (well-maintained, fast, Python). Document reason.

**Schema:**

```python
@dataclass
class TopologicalUnknownReport:
    query: str
    query_embedding: np.ndarray
    nearest_belief_distance: float
    persistence_diagram: list[tuple[float, float]]  # (birth, death) pairs
    falls_in_persistent_hole: bool                   # is query in a topology hole?
    hole_persistence: float                          # if yes, how persistent
    epistemic_status: str                            # "KNOWN" | "UNCERTAIN" | "UNKNOWN_STRUCTURAL"
```

**Algorithm:**
```python
def measure_unknown(query: str, beliefs: list[Belief], k: int = 50) -> TopologicalUnknownReport:
    """
    1. Embed query.
    2. Build Vietoris-Rips complex on top-K nearest beliefs.
    3. Compute persistence diagram (H0, H1).
    4. If query embedding falls inside a persistent 1-cycle in H1:
       → UNKNOWN_STRUCTURAL: brain has a topological hole here
    5. Else if nearest_belief_distance < 0.3:
       → KNOWN: relevant beliefs exist
    6. Else:
       → UNCERTAIN: outside known beliefs but no structural hole
    """
```

**Integration:** `recall(query)` augmented to optionally return TopologicalUnknownReport. Default behavior unchanged. Opt-in via `with_topology=True` parameter.

**MCP tool:** `recall_with_topology(query)` — exposes the augmented recall.

## Files

| File | Change |
|---|---|
| `brain/topology/__init__.py` | NEW |
| `brain/topology/persistence.py` | NEW — gudhi wrapper, persistence diagrams |
| `brain/topology/unknown_detector.py` | NEW — TopologicalUnknownReport + measure_unknown |
| `brain/mcp/tools.py` | Modified — add recall_with_topology tool |
| `brain/mcp/server.py` | Modified — register tool |
| `brain/tests/test_topology.py` | NEW — 10 tests |
| `requirements.txt` | Modified — add gudhi |

## Tests (10, target +10)

1. `test_persistence_computes_h0_h1`
2. `test_persistence_diagram_shape`
3. `test_known_query_close_to_belief`
4. `test_uncertain_query_far_from_all`
5. `test_unknown_structural_in_hole`
6. `test_persistence_threshold_tunable`
7. `test_recall_with_topology_returns_report`
8. `test_topology_handles_empty_belief_set`
9. `test_topology_handles_single_belief`
10. `test_epistemic_status_categorization`

## Architectural escalations

- gudhi can be heavy (compiled C++). If install fails on Fedora, fall back to scikit-tda or ripser. Document.
- TDA is O(N^3) worst case for persistent homology. Cap at top-K=50 nearest beliefs to keep it tractable.
- "Falls in persistent hole" requires testing point-in-polygon in high-dim space. Project to 2D via PCA or UMAP for the geometric test. Document the dimensionality reduction choice.

## Calibra write-back

```
calibra.observe_text("Phase 5.21 TDA UNKNOWN detection. Persistence homology
on belief graph identifies structural holes. UNKNOWN now has 3 epistemic
sub-statuses: KNOWN (close belief), UNCERTAIN (far from all), UNKNOWN_STRUCTURAL
(falls in persistent topology hole). Library: gudhi. Citation: Carlsson 2009,
Edelsbrunner Harer 2010.")
```

## Commit message

```
Phase 5.21: TDA UNKNOWN detection

Topological Data Analysis on belief graph identifies structural holes —
regions where the brain has measured (not defaulted) ignorance.

UNKNOWN becomes a measured topological property:
- KNOWN: query near existing beliefs
- UNCERTAIN: query far from all beliefs but no structural pattern
- UNKNOWN_STRUCTURAL: query falls in persistent 1-cycle in belief graph

Library: gudhi for persistence homology.

MCP tool: recall_with_topology(query).

10 new tests.

Citations:
- Carlsson G (2009). Topology and data. Bull Amer Math Soc.
- Edelsbrunner H, Harer J (2010). Computational Topology: An Introduction.
```

---

# Phase 5.22 — QuantumBelief prototype — WAVE C

## Problem statement

Phase 5.20 added phase encoding to single beliefs. Phase 5.22 builds the full QuantumBelief class — complex-amplitude belief representation with unitary update operators and Born-rule measurement.

Differences from classical Categorical:
- State vector: amplitude across N possible values (complex-valued)
- Update via unitary operators (preserves L2 norm)
- Measurement collapses to classical probability via Born rule (|c|²)
- Two QuantumBeliefs can be entangled (Phase 5.22 v1: entanglement is reserved for future phase)

This is the genuine quantum-cognitive primitive. Classical Bayesian update is a special case of unitary update on real amplitudes.

## Architectural decisions

**Schema:**

```python
@dataclass
class QuantumBelief:
    hint: str
    state_vector: np.ndarray  # complex128, shape (N,), L2-normalized
    basis_labels: list[str]    # what each component represents
    n_updates: int
    last_updated_at: datetime
    
    def measure(self) -> dict[str, float]:
        """Born rule: P(label) = |amplitude|^2 for each basis state."""
        return {label: abs(amp)**2 for label, amp in zip(self.basis_labels, self.state_vector)}
    
    def expected_value(self) -> str:
        """Most likely measurement outcome."""
        probs = self.measure()
        return max(probs, key=probs.get)
```

**Update operator:**

```python
def unitary_update(belief: QuantumBelief, observation: str, evidence_strength: float) -> QuantumBelief:
    """
    Apply a unitary rotation toward the observation basis state.
    
    Algorithm:
      1. Identify basis index of observation (or add new basis if novel).
      2. Construct rotation operator U(theta) where theta = evidence_strength * pi/4.
      3. Apply: new_state = U @ old_state
      4. Verify L2 norm = 1.0 (within tolerance).
    
    Different from classical Bayesian update: preserves coherence between basis
    states. Classical update destroys coherence by collapsing to a single
    probability distribution.
    """
```

**Quantum-classical bridge:**

```python
def from_categorical(cat: Categorical) -> QuantumBelief:
    """Convert classical Categorical to QuantumBelief.
    State vector amplitudes = sqrt(probabilities), all real and positive.
    """

def to_categorical(qb: QuantumBelief) -> Categorical:
    """Born-rule measurement collapses to classical Categorical.
    Loses coherence information."""
```

**MCP tool:** `recall_quantum(query)` — returns QuantumBelief states for matching beliefs.

## Files

| File | Change |
|---|---|
| `brain/quantum/amplitude_belief/__init__.py` | NEW |
| `brain/quantum/amplitude_belief/quantum_belief.py` | NEW — QuantumBelief class |
| `brain/quantum/amplitude_belief/unitary.py` | NEW — unitary_update |
| `brain/quantum/amplitude_belief/bridge.py` | NEW — to/from Categorical |
| `brain/mcp/tools.py` | Modified — add recall_quantum tool |
| `brain/mcp/server.py` | Modified — register tool |
| `brain/tests/test_quantum_belief.py` | NEW — 12 tests |

## Tests (12, target +12)

1. `test_quantum_belief_state_vector_l2_normalized`
2. `test_quantum_belief_measure_born_rule`
3. `test_quantum_belief_expected_value`
4. `test_unitary_update_preserves_l2_norm`
5. `test_unitary_update_evidence_strength_zero_no_change`
6. `test_unitary_update_evidence_strength_max_full_rotation`
7. `test_unitary_update_handles_novel_basis_observation`
8. `test_categorical_to_quantum_amplitudes_sqrt_probs`
9. `test_quantum_to_categorical_born_rule_recovers_probs`
10. `test_quantum_belief_round_trip_serialization`
11. `test_recall_quantum_returns_state_vectors`
12. `test_quantum_belief_complementary_to_categorical`

## Architectural escalations

- Unitary update preserves coherence; Born-rule measurement collapses it. Document this asymmetry as the central design point.
- For now, QuantumBeliefs are single (not entangled). Multi-belief entanglement (true quantum-cognitive correlation) is reserved for a future phase.
- Verify L2 norm preservation with tolerance 1e-9. Numerical drift over many updates is documented.

## Calibra write-back

```
calibra.observe_text("Phase 5.22 QuantumBelief prototype. Complex amplitude
state vector, unitary update preserves L2 norm and coherence, Born rule
collapse to classical Categorical on measurement. Bridge: from/to Categorical.
Single beliefs only — entanglement reserved for future. Citation: Busemeyer
Bruza 2012, Pothos Busemeyer 2022.")
```

## Commit message

```
Phase 5.22: QuantumBelief prototype

Complex-amplitude belief representation. State vector preserves coherence
between basis states; unitary update operators preserve L2 norm; Born-rule
measurement collapses to classical Categorical when queried.

Bridge functions: from_categorical (sqrt-amplitude conversion), to_categorical
(Born-rule measurement, loses coherence).

Single beliefs only — multi-belief entanglement reserved for future phase.

12 new tests verifying L2 norm preservation, Born rule, unitary structure,
classical-quantum round trips.

Citations:
- Busemeyer JR, Bruza PD (2012). Quantum Models of Cognition and Decision.
- Pothos EM, Busemeyer JR (2022). Quantum cognition. Annual Review of
  Psychology, 73, 749-778.
- Aerts D et al. (2023). Quantum-like models for measuring multi-way
  uncertainty.
```

---

# Phase 5.23 — Tensor network compression — WAVE C

## Problem statement

Calibra's storage scales linearly with belief count. At 100K+ beliefs the JSON-or-SQLite belief store becomes unwieldy for joint queries. Tensor networks (specifically Matrix Product States, MPS) compress joint distributions sub-exponentially.

This phase ships an MPS-based compression layer for the belief store. Storage size grows as `O(N * D^2)` where N is beliefs and D is bond dimension (typically D=10-100). For correlated beliefs, this is far smaller than naive `O(N * V)` where V is vocabulary size.

## Architectural decisions

**Schema:**

```python
@dataclass
class MPSBeliefStore:
    bond_dim: int                        # D, typically 10-100
    n_sites: int                         # N, number of belief positions
    site_tensors: list[np.ndarray]       # list of (D, V, D) tensors
    site_labels: list[str]               # belief identifiers per site
```

**Compression algorithm:**

```python
def compress_to_mps(beliefs: list[Categorical], bond_dim: int = 20) -> MPSBeliefStore:
    """
    1. Build joint distribution tensor T over all beliefs (truncated to top-V values per site).
    2. SVD decomposition: T = U S V^T at each site, truncate singular values to bond_dim.
    3. Distribute factors across N MPS site tensors.
    4. Verify reconstruction error < epsilon.
    """

def query_mps(store: MPSBeliefStore, hint: str) -> Categorical:
    """
    Recover the marginal distribution at a specific site.
    O(N * D^2 * V) per query.
    """
```

**Library choice:** use `quimb` for MPS operations (Python, well-maintained). Document.

**Integration:** MPSBeliefStore is OPTIONAL — alongside the SQLite store, not replacing. Brains opt in via `CALIBRA_USE_MPS_COMPRESSION=1`. Default OFF.

## Files

| File | Change |
|---|---|
| `brain/quantum/tensor/__init__.py` | NEW |
| `brain/quantum/tensor/mps_store.py` | NEW — MPSBeliefStore + compress + query |
| `brain/quantum/tensor/svd_truncate.py` | NEW — SVD truncation utilities |
| `brain/mcp/tools.py` | Modified — add `compress_brain` tool |
| `brain/tests/test_mps_compression.py` | NEW — 10 tests |
| `requirements.txt` | Modified — add quimb |

## Tests (10, target +10)

1. `test_mps_compress_reconstruction_error_bounded`
2. `test_mps_compress_storage_smaller_than_naive`
3. `test_mps_query_recovers_correct_marginal`
4. `test_mps_bond_dim_tradeoff_quality_vs_size`
5. `test_mps_handles_uncorrelated_beliefs`
6. `test_mps_handles_strongly_correlated_beliefs`
7. `test_mps_round_trip_serialization`
8. `test_compress_brain_mcp_tool`
9. `test_mps_query_complementary_to_sqlite_recall`
10. `test_mps_handles_zero_belief_edge_case`

## Architectural escalations

- quimb is heavy (numpy + tensor algebra). If install fails, fall back to manual SVD-based MPS using just numpy. Document the tradeoff.
- Bond dim choice is empirical. Document `bond_dim=20` default and explain rationale (typical correlation depth in semantic-categorical data).
- Storage gains only materialize for correlated beliefs. For uncorrelated beliefs, MPS is no better than naive storage. Document.

## Calibra write-back

```
calibra.observe_text("Phase 5.23 tensor network compression via MPS. Bond
dim 20 default. Library: quimb. Storage O(N*D^2) vs naive O(N*V). Optional —
CALIBRA_USE_MPS_COMPRESSION=1 opt-in. Compress old uncorrelated beliefs
provides no gain; correlated belief clusters compress significantly.
Citation: Orús 2014, Schollwöck 2011, Stoudenmire Schwab 2016.")
```

## Commit message

```
Phase 5.23: tensor network compression via Matrix Product States

MPSBeliefStore compresses joint belief distributions sub-exponentially.
O(N * D^2) storage where D is bond dimension, vs naive O(N * V).

Algorithm: SVD decomposition with bond-dim truncation per site.
Library: quimb.

Optional — CALIBRA_USE_MPS_COMPRESSION=1 opt-in. Default OFF (SQLite
store from Path A 5.10 remains primary).

10 new tests verifying reconstruction quality, storage size reduction,
correlation-dependent gains.

Citations:
- Orús R (2014). A practical introduction to tensor networks. Annals of
  Physics 349, 117-158.
- Schollwöck U (2011). The density-matrix renormalization group in the
  age of matrix product states. Annals of Physics 326, 96-192.
- Stoudenmire EM, Schwab DJ (2016). Supervised Learning with Tensor
  Networks. NIPS 2016.
```

---

# Final reviewer phase

After all 5 commits land:

1. Verify all commits pushed
2. Verify test count: ≥ 607 (5.19: 0, 5.20: +12, 5.21: +10, 5.22: +12, 5.23: +10 = 44 new tests)
3. Verify no co-author trailers
4. Read design doc + each phase's commits
5. Run end-to-end smoke:
   ```bash
   CALIBRA_DRAIN_DISABLED=1 python -c "
   from brain.quantum.phase_belief.belief import PhaseEncodedBelief
   from brain.quantum.amplitude_belief.quantum_belief import QuantumBelief
   from brain.topology.unknown_detector import measure_unknown
   import numpy as np
   
   # Phase belief test
   p1 = PhaseEncodedBelief('test', 'X', complex(0.7, 0.3))
   print('Phase belief reliability:', p1.reliability)
   
   # Quantum belief test
   qb = QuantumBelief('hint', np.array([0.6, 0.8], dtype=complex), ['a', 'b'], 0)
   print('Born rule measurement:', qb.measure())
   "
   ```
6. Query Calibra for accumulated lessons:
   ```
   calibra.recall(query="Layer 3 quantum-classical lessons")
   calibra.recall(query="phase encoded TDA quantum belief tensor")
   ```
7. Generate research note at `~/brain-experiments/RESEARCH_NOTE_LAYER_3_<date>.md` summarizing:
   - 5 commits (4 implementation + 1 design)
   - 44 new tests
   - 4 quantum-classical primitives shipped
   - Citations integrated
   - Outstanding research questions (deferred to Phase 6.10)
   - Position paper outline (Stanford MACI as anchor)

---

# Cross-phase summary

```
Wave A (sequential):
  Phase 5.19 design doc       → 0 tests, 1 doc

Wave B (parallel):
  Phase 5.20 phase encoded    → +12 tests
  Phase 5.21 TDA UNKNOWN      → +10 tests

Wave C (parallel):
  Phase 5.22 QuantumBelief    → +12 tests
  Phase 5.23 tensor compress  → +10 tests

Net: 563 → 607+ tests across 5 commits + 1 design doc + 1 research note.
```

---

# Launch command

```
/godmode-engineer-prompter

Path D Layer 3 quantum-classical spec is at PATH_D_LAYER_3_QUANTUM_SPEC.md.
Read it and execute all 5 phases per the three-wave orchestration shape
using ruflo's swarm + agent_spawn tools.

WAVE A: phase_5_19_layer_3_design runs SEQUENTIALLY from this lead session.
This is doc-only work — design doc must exist before implementation phases.
Write to Calibra after commit.

WAVE B: spawn phase_5_20_phase_encoded and phase_5_21_tda_unknown in
PARALLEL. File footprints disjoint: 5.20 owns brain/quantum/phase_belief/,
5.21 owns brain/topology/. Wait for both. Write to Calibra.

WAVE C: spawn phase_5_22_quantum_belief and phase_5_23_tensor_compress in
PARALLEL. Disjoint NEW directories. Wait for both. Write to Calibra.

FINAL: reviewer agent runs read-only, queries calibra, generates
RESEARCH_NOTE_LAYER_3_<date>.md.

SKILLS ACTIVE: invoke /godmode-engineer-prompter at start of every phase.

MATHEMATICAL CORRECTNESS RULE: this is research code. Tests must verify
math is correct (unitary updates preserve L2 norm, persistence diagrams
capture known holes, MPS reconstruction error bounded, phase interference
modes correct). DO NOT optimize for performance. Performance benchmarking
is Phase 6.10, deferred.

CITATION REQUIREMENT: every new module's docstring cites the paper(s) the
math comes from. Quantum cognition (Busemeyer/Bruza/Pothos), TDA (Carlsson/
Edelsbrunner-Harer), tensor networks (Orús/Schollwöck/Stoudenmire-Schwab),
quantum-like Bayesian (Aerts).

[STANDARD AUTONOMY + RESEARCH AUTHORITY + CALIBRA SELF-LEARNING + HARD-STOP +
PARTIAL-SHIPPING + NO-CO-AUTHOR-TRAILERS + PUSH-AFTER-COMMIT + WAVE-B/C-FALLBACK +
MCP-RECONNECT + MEMORY-MITIGATION rules apply, identical to Path A spec.]

Begin with Wave A.
```

---

# Ship it

```bash
cp ~/Downloads/PATH_D_LAYER_3_QUANTUM_SPEC.md ~/brain-experiments/
```

Open Cursor, paste launch command. This is the most ambitious of the four paths — Layer 3 research code. Tests verify math; performance benchmarking deferred to Phase 6.10.
