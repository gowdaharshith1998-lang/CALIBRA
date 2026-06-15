"""Phase 6.9 — Cross-benchmark synthesis report generator.

Reads raw JSON outputs for:
  - Phase 6.5 LoCoMo: `benchmarks/locomo/results/raw_*_6_5.json`
  - Phase 6.6 KalshiBench: `benchmarks/kalshi/results/raw_*.json`
  - Phase 6.7 SeekBench: `benchmarks/seek/results/raw_*.json`
  - Phase 6.8 HaluEval: `benchmarks/halu_eval/results/raw_*.json`

If raw files are missing or contain placeholder shapes, the generator fails by
default. Pass ``--allow-partial`` only when you explicitly want an incomplete
methodology report.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _fmt_na(v: float | None, *, digits: int = 3) -> str:
    if v is None:
        return "N/A"
    return f"{v:.{digits}f}"


def _fmt_ci(
    base: float | None, ci: tuple[float, float] | None, *, digits: int = 3, pct: bool = False
) -> str:
    if base is None or ci is None:
        return "N/A"
    if pct:
        b = base * 100.0
        lo, hi = ci[0] * 100.0, ci[1] * 100.0
        return f"{b:.1f}% [{lo:.1f}, {hi:.1f}]"
    return f"{base:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def _bootstrap_ci_mean(
    vals: list[float], *, n: int = 2000, seed: int = 42
) -> tuple[float, float] | None:
    if not vals:
        return None
    import random

    rng = random.Random(seed)
    k = len(vals)
    means: list[float] = []
    for _ in range(n):
        means.append(sum(vals[rng.randrange(0, k)] for _ in range(k)) / k)
    means.sort()
    lo = means[int(0.025 * (n - 1))]
    hi = means[int(0.975 * (n - 1))]
    return (lo, hi)


@dataclass(frozen=True)
class BenchmarkRow:
    name: str
    calibra: str
    baseline: str
    delta: str


def _locomo_row(*, allow_partial: bool) -> tuple[BenchmarkRow, dict[str, Any]]:
    p_base = ROOT / "benchmarks/locomo/results/raw_baseline_6_5.json"
    p_cal = ROOT / "benchmarks/locomo/results/raw_calibra_6_5.json"
    meta: dict[str, Any] = {"paths": {"baseline": str(p_base), "calibra": str(p_cal)}}
    try:
        jb = _read_json(p_base)
        jc = _read_json(p_cal)
        arms_b = jb.get("arms", {})
        arms_c = jc.get("arms", {})
        if not arms_b or not arms_c:
            raise ValueError("placeholder")
        # Expected shape once run: {arms: {arm_name: {aggregate: {f1: ...}}}}
        f1_b = float(arms_b["claude-baseline"]["aggregate"]["f1"])
        f1_c = float(arms_c["calibra-on-claude"]["aggregate"]["f1"])
        delta = f1_c - f1_b
        row = BenchmarkRow(
            name="LoCoMo F1",
            calibra=_fmt_na(f1_c),
            baseline=_fmt_na(f1_b),
            delta=_fmt_na(delta, digits=3),
        )
        meta |= {"computed": {"f1_baseline": f1_b, "f1_calibra": f1_c}}
        return row, meta
    except Exception as e:
        if not allow_partial:
            raise RuntimeError(f"LoCoMo real results unavailable: {type(e).__name__}: {e}") from e
        meta |= {"status": "partial", "error": f"{type(e).__name__}: {e}"}
        row = BenchmarkRow(name="LoCoMo F1", calibra="N/A", baseline="N/A", delta="N/A")
        return row, meta


def _kalshi_row(*, allow_partial: bool) -> tuple[BenchmarkRow, dict[str, Any]]:
    p_base = ROOT / "benchmarks/kalshi/results/raw_baseline.json"
    p_cal = ROOT / "benchmarks/kalshi/results/raw_calibra.json"
    meta: dict[str, Any] = {"paths": {"baseline": str(p_base), "calibra": str(p_cal)}}
    try:
        jb = _read_json(p_base)
        jc = _read_json(p_cal)
        if int(jb.get("n_total", 0)) == 0 or int(jc.get("n_total", 0)) == 0:
            raise ValueError("placeholder")
        from benchmarks.kalshi.scorer import bootstrap_metric_ci, expected_calibration_error

        pb = [float(r["probability_yes"]) for r in jb.get("records", []) if not r.get("error")]
        yb = [int(r["outcome"]) for r in jb.get("records", []) if not r.get("error")]
        pc = [float(r["probability_yes"]) for r in jc.get("records", []) if not r.get("error")]
        yc = [int(r["outcome"]) for r in jc.get("records", []) if not r.get("error")]
        ece_b, lo_b, hi_b = bootstrap_metric_ci(
            pb, yb, lambda ps, ys: expected_calibration_error(ps, ys, n_bins=10), n=2000
        )
        ece_c, lo_c, hi_c = bootstrap_metric_ci(
            pc, yc, lambda ps, ys: expected_calibration_error(ps, ys, n_bins=10), n=2000
        )
        delta = ece_c - ece_b  # lower is better; negative delta is win
        row = BenchmarkRow(
            name="KalshiBench ECE",
            calibra=_fmt_ci(ece_c, (lo_c, hi_c)),
            baseline=_fmt_ci(ece_b, (lo_b, hi_b)),
            delta=_fmt_na(delta, digits=3),
        )
        meta |= {"computed": {"ece_baseline": ece_b, "ece_calibra": ece_c}}
        return row, meta
    except Exception as e:
        if not allow_partial:
            raise RuntimeError(
                f"KalshiBench real results unavailable: {type(e).__name__}: {e}"
            ) from e
        meta |= {"status": "partial", "error": f"{type(e).__name__}: {e}"}
        row = BenchmarkRow(name="KalshiBench ECE", calibra="N/A", baseline="N/A", delta="N/A")
        return row, meta


def _seek_row(*, allow_partial: bool) -> tuple[BenchmarkRow, dict[str, Any]]:
    p_base = ROOT / "benchmarks/seek/results/raw_baseline.json"
    p_cal = ROOT / "benchmarks/seek/results/raw_calibra.json"
    meta: dict[str, Any] = {"paths": {"baseline": str(p_base), "calibra": str(p_cal)}}
    try:
        jb = _read_json(p_base)
        jc = _read_json(p_cal)
        if int(jb.get("n_total", 0)) == 0 or int(jc.get("n_total", 0)) == 0:
            raise ValueError("placeholder")
        vb = [float(r["scores"]["combined"]) for r in jb.get("records", []) if not r.get("error")]
        vc = [float(r["scores"]["combined"]) for r in jc.get("records", []) if not r.get("error")]
        if not vb or not vc:
            raise ValueError("no usable records")
        mb = sum(vb) / len(vb)
        mc = sum(vc) / len(vc)
        ci_b = _bootstrap_ci_mean(vb)
        ci_c = _bootstrap_ci_mean(vc)
        row = BenchmarkRow(
            name="SeekBench score",
            calibra=_fmt_ci(mc, ci_c),
            baseline=_fmt_ci(mb, ci_b),
            delta=_fmt_na(mc - mb, digits=3),
        )
        meta |= {"computed": {"combined_baseline": mb, "combined_calibra": mc}}
        return row, meta
    except Exception as e:
        if not allow_partial:
            raise RuntimeError(
                f"SeekBench real results unavailable: {type(e).__name__}: {e}"
            ) from e
        meta |= {"status": "partial", "error": f"{type(e).__name__}: {e}"}
        row = BenchmarkRow(name="SeekBench score", calibra="N/A", baseline="N/A", delta="N/A")
        return row, meta


def _halu_row(*, allow_partial: bool) -> tuple[BenchmarkRow, dict[str, Any]]:
    p_base = ROOT / "benchmarks/halu_eval/results/raw_baseline.json"
    p_cal = ROOT / "benchmarks/halu_eval/results/raw_calibra.json"
    meta: dict[str, Any] = {"paths": {"baseline": str(p_base), "calibra": str(p_cal)}}
    try:
        jb = _read_json(p_base)
        jc = _read_json(p_cal)
        if int(jb.get("n_total", 0)) == 0 or int(jc.get("n_total", 0)) == 0:
            raise ValueError("placeholder")
        rb = [r for r in jb.get("records", []) if not r.get("error")]
        rc = [r for r in jc.get("records", []) if not r.get("error")]
        if not rb or not rc:
            raise ValueError("no usable records")
        hb = [1.0 if r.get("hallucinated") else 0.0 for r in rb]
        hc = [1.0 if r.get("hallucinated") else 0.0 for r in rc]
        mb = sum(hb) / len(hb)
        mc = sum(hc) / len(hc)
        ci_b = _bootstrap_ci_mean(hb)
        ci_c = _bootstrap_ci_mean(hc)
        row = BenchmarkRow(
            name="HaluEval halluc%",
            calibra=_fmt_ci(mc, ci_c, pct=True),
            baseline=_fmt_ci(mb, ci_b, pct=True),
            delta=_fmt_na((mc - mb) * 100.0, digits=1) + " pp",
        )
        meta |= {"computed": {"halluc_rate_baseline": mb, "halluc_rate_calibra": mc}}
        return row, meta
    except Exception as e:
        if not allow_partial:
            raise RuntimeError(f"HaluEval real results unavailable: {type(e).__name__}: {e}") from e
        meta |= {"status": "partial", "error": f"{type(e).__name__}: {e}"}
        row = BenchmarkRow(name="HaluEval halluc%", calibra="N/A", baseline="N/A", delta="N/A")
        return row, meta


def _stouffer_methodology_md() -> str:
    return (
        "Once per-benchmark p-values exist (one-sided in Calibra-favorable direction),\n"
        "we will combine evidence using **Stouffer's Z**:\n\n"
        "- Convert each p-value \\(p_i\\) to z-score: \\(z_i = \\Phi^{-1}(1 - p_i)\\)\n"
        "- Optionally weight by sample size \\(w_i\\) (default unweighted \\(w_i=1\\))\n"
        "- Combine: \\(Z = \\frac{\\sum_i w_i z_i}{\\sqrt{\\sum_i w_i^2}}\\)\n"
        "- Convert back to p-value: \\(p = 1 - \\Phi(Z)\\)\n\n"
        "We will also report a meta-analytic effect-size summary (sign-corrected deltas) and\n"
        "a simple 'wins out of 4' count with per-benchmark significance gating.\n"
    )


def generate_report(*, out_path: Path, generated_at: float, allow_partial: bool = False) -> str:
    rows: list[BenchmarkRow] = []
    details: dict[str, Any] = {"generated_at": generated_at, "benchmarks": {}}

    loc, m_loc = _locomo_row(allow_partial=allow_partial)
    kal, m_kal = _kalshi_row(allow_partial=allow_partial)
    sek, m_sek = _seek_row(allow_partial=allow_partial)
    hal, m_hal = _halu_row(allow_partial=allow_partial)
    for r, m in ((loc, m_loc), (kal, m_kal), (sek, m_sek), (hal, m_hal)):
        rows.append(r)
        details["benchmarks"][r.name] = m

    headline_table = "\n".join(
        [
            "| Benchmark | Calibra | Baseline | Δ |",
            "|---|---:|---:|---:|",
            *[f"| {r.name} | {r.calibra} | {r.baseline} | {r.delta} |" for r in rows],
        ]
    )

    md = f"""## Phase 6.9 — Cross-benchmark synthesis report

**Status**: **{"partial" if allow_partial else "complete from real benchmark records"}**

This report is generated by `benchmarks/cross_benchmark_synthesis.py`.

### Executive summary

All four benchmark harnesses (6.5/6.6/6.7/6.8) are shipped, tested, and ready to run.
This synthesis reads only real benchmark records by default. Placeholder raw JSONs
cause the generator to fail before writing a report.

### Headline results

{headline_table}

### Statistical synthesis

{_stouffer_methodology_md()}

### Per-benchmark status + scaffolding shipped

- **Phase 6.5 LoCoMo**: report row is populated only from real raw records.
- **Phase 6.6 KalshiBench**: report row is populated only from real raw records.
- **Phase 6.7 SeekBench**: report row is populated only from real raw records.
- **Phase 6.8 HaluEval**: report row is populated only from real raw records.

### Run commands to fill in placeholders

LoCoMo (Phase 6.5):

```bash
python -m benchmarks.locomo.stratified_sample \\
  ~/.calibra/datasets/locomo/locomo.json \\
  ~/.calibra/datasets/locomo/locomo_200.json \\
  --n 200 --seed 42

python -m benchmarks.locomo.runner --arm claude-baseline \\
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \\
  --output benchmarks/locomo/results/raw_baseline_6_5.json \\
  --concurrency 10 --judge-model claude-sonnet-4-6

CALIBRA_EXTRACTION_MODEL=claude-haiku-4-5 \\
python -m benchmarks.locomo.runner --arm calibra-on-claude \\
  --dataset ~/.calibra/datasets/locomo/locomo_200.json \\
  --output benchmarks/locomo/results/raw_calibra_6_5.json \\
  --concurrency 10 --full-drain --recall-limit 15 --equalized-context \\
  --judge-model claude-sonnet-4-6
```

KalshiBench (Phase 6.6) — **concurrency must be exactly 5**:

```bash
python -m benchmarks.kalshi.runner --arm claude-baseline \\
  --output benchmarks/kalshi/results/raw_baseline.json \\
  --concurrency 5 --limit 300 --seed 42

python -m benchmarks.kalshi.runner --arm calibra-on-claude \\
  --output benchmarks/kalshi/results/raw_calibra.json \\
  --concurrency 5 --limit 300 --seed 42
```

SeekBench (Phase 6.7) — **concurrency must be exactly 5**:

```bash
python -m benchmarks.seek.runner --arm claude-baseline \\
  --output benchmarks/seek/results/raw_baseline.json \\
  --concurrency 5 --limit 500 --seed 42

python -m benchmarks.seek.runner --arm calibra-on-claude \\
  --output benchmarks/seek/results/raw_calibra.json \\
  --concurrency 5 --limit 500 --seed 42
```

HaluEval (Phase 6.8) — **concurrency must be exactly 5**:

```bash
python -m benchmarks.halu_eval.runner --arm claude-baseline \\
  --output benchmarks/halu_eval/results/raw_baseline.json \\
  --concurrency 5 --n 1000 --seed 42

python -m benchmarks.halu_eval.runner --arm calibra-on-claude \\
  --output benchmarks/halu_eval/results/raw_calibra.json \\
  --concurrency 5 --n 1000 --seed 42
```

### Architectural decisions captured across phases

- **Global concurrency constraint**: Phase 6.6/6.7/6.8 runners hard-reject any `--concurrency` other than **5**.
- **KalshiBench dataset fallback**: primary dataset URL was gated in this environment; loader falls back to `2084Collective/kalshibench-v2`.
- **SeekBench repo movement**: spec repo `SeekBench/SeekBench` returned 404; loader attempts discovered fallback `SHAO-Jiaqi757/SeekBench` and supports local `--dataset`.
- **Scorer designs**:
  - **LoCoMo**: token heuristics + optional Sonnet LLM-judge scorer for faithfulness.
  - **KalshiBench**: ECE (10 bins) + Brier + reliability bins.
  - **SeekBench**: three sub-scores (grounded reasoning, evidence recovery, calibration alignment) with equal-weight combined score; Calibra arm forces **UNKNOWN** when recall is empty.
  - **HaluEval**: deterministic binary hallucination classifier; runner reports overall + per-task-type rates once populated.

### Calibra position paper outline

Once Path C live numbers exist, pull accumulated lessons via:

```python
calibra.recall(query="Path C benchmark sweep results")
calibra.recall(query="LoCoMo KalshiBench SeekBench HaluEval")
```

Outline stub:

1. Motivation: calibrated cognition for Company Brain agents
2. Architecture: belief substrate + recall-driven context selection + epistemic tags (KNOW/UNCERTAIN/UNKNOWN)
3. Methods: four-benchmark sweep + constraints (concurrency caps, dataset fallbacks)
4. Results: 4-row headline + meta-analysis (Stouffer)
5. Failure modes + limitations: when recall is empty, UNKNOWN is enforced (SeekBench); dataset gating and sandbox constraints
6. Implications: Stanford MACI framing; YC pitch; blog post + ICLR draft

---

**Generator metadata**:

```json
{json.dumps(details, indent=2)}
```
"""
    out_path.write_text(md)
    return md


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default=None, help="Override date (YYYY-MM-DD)")
    ap.add_argument("--out", type=Path, default=None, help="Override output path")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write a partial report when upstream real results are missing",
    )
    args = ap.parse_args(argv)

    date = args.date or time.strftime("%Y-%m-%d")
    out_path = args.out or (ROOT / "benchmarks" / f"CROSS_BENCHMARK_REPORT_{date}.md")
    generate_report(out_path=out_path, generated_at=time.time(), allow_partial=args.allow_partial)
    print(str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
