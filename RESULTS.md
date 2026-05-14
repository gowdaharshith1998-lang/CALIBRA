# Results

## v0.2.0

This release ships the implementation work for the conservative cut. It does not claim fresh cross-benchmark wins that were not actually run.

### LoCoMo

- Runner change shipped: `benchmarks/locomo/runner.py` now supports `--drain-cap` with `None` as the unlimited default.
- Full rerun status: deferred pending API budget allocation.
- Historical reference: the latest checked-in LoCoMo reports remain `benchmarks/locomo/results/REPORT_2026-05-05.md` and `benchmarks/locomo/results/REPORT_6_5_2026-05-04.md` until the rerun is funded.

### HaluEval / KalshiBench / SeekBench

- Runner status: scaffolded and still available.
- Full benchmark runs: deferred pending API budget allocation.
- v0.2.0 claim: no new end-to-end benchmark numbers are being reported for these suites.
- Historical reference: existing checked-in reports are `benchmarks/halu_eval/results/REPORT_6_8_2026-05-05.md`, `benchmarks/kalshi/results/REPORT_6_6_2026-05-05.md`, and `benchmarks/seek/results/REPORT_6_7_2026-05-05.md`.

### Phase 3 interference ablation

Source: `experiments/results/phase_modulation_ablation.json`

| Mode | Answered | Diversity | EIG/posterior correlation | Calibration accuracy |
|---|---:|---:|---:|---:|
| `no_modulation` | 13/30 | 0.60 | 1.0000 | 1.0000 |
| `legacy_constants` | 13/30 | 0.60 | 0.9999 | 1.0000 |
| `real_interference` | 13/30 | 0.60 | 0.6185 | 1.0000 |
| `random_factor` | 13/30 | 0.60 | 0.9353 | 1.0000 |

Interpretation:

- On the current 30-case calibration fixture, `no_modulation` won.
- The fixture is too small to treat this as a general verdict on quantum-style interference.
- The real interference math remains implemented and callable; the default stays with the fixture winner instead of preserving unexplained constants.

### Conformal holdout

- Holdout source: `benchmarks/locomo/results/raw_calibra.json`
- Derived artifact: `brain/data/calibration_holdout_v1.jsonl`
- Size: 500 rows
- Alpha: `0.1`
- Empirical retained-correct coverage on the holdout proxy: `0.914`

The holdout confidence field is a documented proxy derived from raw answer fields because the LoCoMo payload does not expose a true calibrated confidence value.

## Historical note

Earlier benchmark prose from v0.1.x is intentionally not repeated here as if it were a v0.2.0 result. Use the reports already checked into the repository for historical context, and treat the v0.2.0 section above as the current release truth.
