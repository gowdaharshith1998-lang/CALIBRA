# MASTER_ROADMAP.md — Calibra v0.2.0 Reality Pass

**Updated:** May 14, 2026
**Branch:** `v0.2.0-make-it-real`

This file records what the codebase actually ships on the conservative v0.2.0 cut. It is a status document, not a vision document.

## v0.2.0 scope

Completed in v0.2.0:

- Phase 1: BMR exported and wired into `HierarchicalNetwork.observe`.
- Phase 2: LoCoMo runner drain-cap fix landed in code. Full rerun deferred pending API budget.
- Phase 3: curiosity interference math replaced with a real overlap-based formulation and a four-mode ablation.
- Phase 4: `brain/quantum_memory/` now uses real complex amplitudes, Born-rule probabilities, projective measurement, Schrodinger evolution, and quantum walks.
- Phase 5: quantum belief bridge is wired into calibration, including contradiction-order inspection and quantum side-channel escalation support.
- Phase 7a: hallucination evaluator replaced with SelfCheckGPT-style consistency scoring.
- Phase 7b: faithfulness evaluator replaced with NLI scoring, with a documented fallback path for constrained environments.
- Phase 7c: reward-hacking detector replaced with a named detector ensemble.
- Phase 8: expected information gain implemented as `H(prior) - E_a[H(posterior)]`.
- Phase 14: conformal prediction wired into calibration from a real 500-row LoCoMo-derived holdout.
- Phase 15: documentation updated to match the code and current benchmark status.

Deferred from v0.2.0:

- Phase 6: TurboQuant + TT-SVD belief compression.
- Phase 9: LoRA, distillation, and EWC training stack.
- Phase 10: dream consolidation.
- Phase 11: LLM-internal attention / KV instrumentation.
- Phase 12: heartbeat publishing BMR / dream / quantum drift events.
- Phase 13: HaluEval, KalshiBench, and SeekBench full benchmark runs.

## Evidence summary

- BMR integration is tested in `brain/tests/test_hierarchy_bmr_integration.py`.
- Quantum-memory math is tested in `brain/tests/test_quantum_memory_real.py`.
- Real evaluators are tested in `brain/tests/test_hallucination_eval_real.py`, `brain/tests/test_faithfulness_eval_real.py`, and `brain/tests/test_reward_hacking_detectors.py`.
- Proper EIG is tested in `brain/tests/test_eig_real.py`.
- Conformal coverage on the LoCoMo-derived holdout is tested in `brain/tests/test_conformal_empirical_coverage.py`.
- Phase-3 interference ablation results are recorded in `experiments/results/phase_modulation_ablation.json`.

## Release boundaries

What v0.2.0 does not claim:

- No fresh LoCoMo API rerun results. The runner fix is shipped; the rerun is budget-gated.
- No HaluEval, KalshiBench, or SeekBench end-to-end numbers.
- No GPU-backed training stack.
- No dream consolidation or neural-internals instrumentation.

Those remain valid v0.2.x or v0.3 work items. This release is the "make the implementation match the module names" cut.
