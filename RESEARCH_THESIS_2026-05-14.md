# Research Thesis — Calibra v0.2.0

## Claim

Calibra v0.2.0 demonstrates that a local belief substrate can make its named algorithms load-bearing instead of decorative: belief reduction is in the observation path, abstention is calibrated from held-out data, evaluator modules perform measurement rather than keyword checks, curiosity is computed as expected information gain, and the quantum-memory package uses actual complex-amplitude state evolution. The release does not claim fresh benchmark wins that were not run.

## What v0.2.0 shows

### 1. Belief reduction is a production dependency

`HierarchicalNetwork.observe()` now increments observation count, triggers `bmr_sweep()` every 10 observations once the network has at least 50 beliefs, and records merge history, so Bayesian Model Reduction is part of steady-state observation rather than an orphaned utility. Code: `brain/core/hierarchy.py:219`. Test: `brain/tests/test_hierarchy_bmr_integration.py:16`.

The integration preserves information rather than just deleting nodes: the BMR integration test verifies both periodic triggering and that evidence logs survive merges. Code: `brain/core/hierarchy.py:227`. Test: `brain/tests/test_hierarchy_bmr_integration.py:54`.

### 2. Bayesian belief updates now feed a calibrated abstention gate

The belief atom still uses the real Bayesian substrate already on disk: when NIG parameters are present, `Belief.update()` dispatches to the Normal-Inverse-Gamma conjugate update rather than a placeholder confidence heuristic. Code: `brain/core/belief.py:87`, `brain/core/belief.py:120`, `brain/core/belief.py:170`. Test: `brain/tests/test_belief.py:49`.

That substrate now feeds a real conformal gate. `Calibrator` loads `brain/data/calibration_holdout_v1.jsonl`, computes a split-conformal threshold from held-out `(confidence, correctness)` rows, and downgrades below-threshold results to `UNKNOWN`. Code: `brain/core/conformal.py:165`, `brain/core/calibration.py:158`, `brain/core/calibration.py:191`, `brain/core/calibration.py:245`. Test: `brain/tests/test_conformal_empirical_coverage.py:7`.

The holdout is not synthetic. It is built from the checked-in LoCoMo raw-answer file, with a documented correctness rule and a documented fallback confidence proxy because the source payload does not expose posterior confidence directly. Code: `scripts/build_calibration_holdout.py:1`, `scripts/build_calibration_holdout.py:56`, `scripts/build_calibration_holdout.py:87`, `scripts/build_calibration_holdout.py:142`. Test: `brain/tests/test_conformal_empirical_coverage.py:7`.

### 3. The quantum layer is mathematical, not just named

The `brain/quantum_memory/` package now carries real quantum primitives: normalized complex state vectors with Born-rule probabilities and inner products, projective collapse via eigendecomposition, Schrodinger evolution with a unitary check, textbook interference terms, and continuous-time quantum walks. Code: `brain/quantum_memory/state.py:9`, `brain/quantum_memory/collapse.py:30`, `brain/quantum_memory/phase.py:10`, `brain/quantum_memory/interference.py:16`, `brain/quantum_memory/traversal.py:129`, `brain/quantum_memory/context_selector.py:14`. Test: `brain/tests/test_quantum_memory_real.py:16`.

The curiosity-side interference path also uses real overlap math. `modulated_eig()` computes the factor `|1 + <A|B>|^2 / 2` from normalized quantum states, and the repository keeps the four-way ablation result on disk instead of hard-coding unexplained constants. Code: `brain/curiosity/interference_reasoner.py:76`, `brain/curiosity/interference_reasoner.py:97`. Test: `brain/tests/test_interference_reasoner.py:185`.

### 4. Eval-gate modules are measuring something real

The hallucination evaluator now follows the SelfCheckGPT pattern: multiple sampled responses are scored pairwise and disagreement raises the hallucination score. In constrained environments the code falls back to a deterministic bag-of-words similarity rather than a keyword list. Code: `brain/eval_gate/hallucination_eval.py:57`, `brain/eval_gate/hallucination_eval.py:79`, `brain/eval_gate/hallucination_eval.py:129`. Test: `brain/tests/test_hallucination_eval_real.py:11`.

The faithfulness evaluator now computes an NLI-style score `P(entailment) - P(contradiction)` using the configured DeBERTa model when available, with a documented local fallback when transformers or torch are unavailable in the environment. Code: `brain/eval_gate/faithfulness_eval.py:45`, `brain/eval_gate/faithfulness_eval.py:104`, `brain/eval_gate/faithfulness_eval.py:134`. Test: `brain/tests/test_faithfulness_eval_real.py:10`.

### 5. Curiosity is information-theoretic rather than heuristic

`brain.curiosity.eig.compute()` now implements expected information gain directly as prior entropy minus expected posterior entropy under sampled answers. That replaces the earlier top-two merge heuristic with the standard quantity the module name implies. Code: `brain/curiosity/eig.py:65`, `brain/curiosity/eig.py:114`. Test: `brain/tests/test_eig_real.py:15`.

## What v0.2.0 does not show

- No fresh LoCoMo benchmark rerun with the unlimited drain path. The runner change is shipped, but the rerun is budget-gated.
- No HaluEval, KalshiBench, or SeekBench end-to-end numbers. The release does not pretend otherwise.
- No GPU-backed training stack. LoRA, distillation, and EWC remain deferred.
- No dream consolidation release claim.
- No LLM-internals instrumentation release claim.

## Bottom line

The defensible v0.2.0 claim is narrow and concrete: Calibra now has a real Bayesian observation-and-abstention core, real evaluator modules, real information-gain curiosity, and real quantum-memory math, with those paths exercised by tests and wired into the production substrate where the code now says they are.
