# Layer 3 — Quantum-inspired classical implementations (design)

**Status**: research prototypes (math-correctness first; performance deferred to Phase 6.10)  
**Spec**: `PATH_D_LAYER_3_QUANTUM_SPEC.md`  

## 1) Why “quantum-inspired classical” in Calibra

Layer 1/2 Calibra works in classical probability space. That choice is correct for most beliefs, but it forces two lossy behaviors in specific regimes:

- **Contradiction handling collapses structure**: classical “average/hedge” merges incompatible hypotheses into a middle that may not correspond to any real latent state.
- **UNKNOWN is defaulted, not measured**: “no retrieved beliefs” does not distinguish “topic unexplored” vs “structural blind spot” in the belief manifold/graph.
- **Joint belief storage scales poorly**: as the network grows, representing joint structure explicitly becomes unwieldy even if local marginals are manageable.

Layer 3 adds **four optional primitives** that complement (not replace) the classical system. Each primitive is a *classical implementation* of mathematical machinery from quantum cognition / TDA / tensor networks, chosen because it provides representational capabilities that classical Bayes typically lacks in the above regimes.

## 2) Guiding constraints (non-negotiable)

- **Classical runtime only**: numpy-first implementations; no quantum hardware assumptions.
- **Opt-in & non-invasive**: existing recall/query behavior must remain available and default.
- **Math correctness over performance**: unitary evolution preserves \(L^2\) norm, Born-rule measurement is \(|\psi|^2\), persistence diagrams match known toy topologies, tensor reconstruction error is bounded by testable thresholds.
- **Citations everywhere**: each new module’s docstring includes paper citations backing the math.

## 3) The four primitives

### 3.1 Phase-encoded beliefs (Phase 5.20)

**Idea**: represent certain beliefs as complex amplitudes \(c = r e^{i\theta}\). The magnitude \(r\) corresponds to strength/reliability; the phase \(\theta\) encodes *why* two beliefs contradict (order/sequence/context).

**Key operation: interference.**

Given two candidate beliefs about the same latent fact, their combination is not a convex average. Instead, they **interfere**:

- **Constructive (aligned phases)**: reinforce / add amplitudes.
- **Destructive (opposed phases)**: cancel / downweight.
- **Orthogonal (independent contexts)**: do not merge; keep both.

**Citations**: Busemeyer & Bruza (2012); Pothos & Busemeyer (2022); Aerts et al. (quantum-like cognition).

### 3.2 TDA UNKNOWN detection (Phase 5.21)

**Idea**: treat belief neighborhoods as a point cloud / graph-derived complex, compute persistent homology, and use **persistent holes** as a measured signature of structural ignorance.

Outcome: UNKNOWN splits into:

- **KNOWN**: close to existing beliefs.
- **UNCERTAIN**: far from beliefs, but no stable structural pattern detected.
- **UNKNOWN_STRUCTURAL**: lies in / near persistent 1-cycles (or higher) indicating an unclosed region in the belief manifold/graph.

**Citations**: Carlsson (2009); Edelsbrunner & Harer (2010). Implementation targets `gudhi` if available.

### 3.3 QuantumBelief prototype (Phase 5.22)

**Idea**: a belief is a normalized complex state vector \(\psi \in \mathbb{C}^N\) in a Hilbert space basis of hypotheses.

- **Evolution**: apply unitary \(U\) to update beliefs while preserving \(\|\psi\|_2 = 1\).
- **Measurement**: compute classical probabilities \(p_i = |\psi_i|^2\) (Born rule) when the system must answer.

Bridge functions provide compatibility with classical categorical beliefs:

- `from_categorical`: amplitudes \(=\sqrt{p}\) (real, non-negative baseline)
- `to_categorical`: probabilities \(=|\psi|^2\) (coherence discarded on collapse)

**Citations**: Busemeyer & Bruza (2012); Pothos & Busemeyer (2022); Aerts et al.

### 3.4 Tensor network compression (Phase 5.23)

**Idea**: compress structured high-dimensional belief distributions using Matrix Product States (MPS) / tensor trains, with bounded approximation error controlled by bond dimension \(D\).

- Storage scales roughly as \(O(N D^2)\) (for fixed local dimension), rather than exponential in \(N\).
- Reconstruction error is measured and bounded in tests; quality/size tradeoff is explicit.

Targets `quimb` if available; otherwise a numpy SVD-based MPS fallback.

**Citations**: Orús (2014); Schollwöck (2011); Stoudenmire & Schwab (2016).

## 4) Integration points (interfaces)

Layer 3 primitives are exposed as *additional* APIs/tools rather than altering the existing one-shot behavior.

- **Phase-encoded recall**: `recall_phase_encoded(...)` (opt-in)
- **Topology-augmented recall**: `recall_with_topology(..., with_topology=True)` (opt-in)
- **Quantum state recall**: `recall_quantum(...)` (opt-in)
- **Compression utility**: `compress_brain(...)` (explicit call; default storage unchanged)

## 5) Verification strategy (what tests must prove)

Layer 3 is research code; tests are not “coverage theater.” They are the **retrocausal filter** on mathematical correctness:

- **Unitary update**: preserves \(L^2\) norm within numerical tolerance.
- **Born rule**: probabilities are non-negative and sum to 1 (within tolerance).
- **Interference modes**: constructive/destructive/orthogonal behaviors match phase relations on controlled inputs.
- **TDA**: persistence diagrams capture known holes on toy datasets; UNKNOWN_STRUCTURAL triggers on known cyclic structure.
- **MPS**: reconstruction error bounded; bond dimension monotonicity (more \(D\) → lower error, typically); marginals recover expected distributions on synthetic examples.

## 6) What Layer 3 is not

- Not quantum hardware, not “quantum supremacy.”
- Not replacing classical Calibra or its calibration/ignorance logic.
- Not an optimization phase. Performance benchmarking and empirical validation belong to Phase 6.10.

