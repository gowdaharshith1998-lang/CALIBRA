"""Ablation over interference modulation modes.

Compares:
  - real_interference: factor = |1 + ⟨A|B⟩|² / 2
  - legacy_constants: 1.10 / 0.50 / 1.0 bucketed
  - random_factor: uniform [0.5, 1.5]
  - no_modulation: factor=1.0

Outputs:
  experiments/results/phase_modulation_ablation.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean

from brain.benchmarks import run_calibration_benchmark as calib_runner
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief
from brain.curiosity.eig import compute as compute_eig
from brain.curiosity.interference_reasoner import Hypothesis, InterferenceModulation, modulated_eig
from brain.quantum.phase_belief.belief import PhaseEncodedBelief
from brain.quantum.phase_belief.phase_derivation import derive_phase


def _normalize_question(case) -> str:
    q = case.get("query", {})
    if "belief_name" in q:
        return f"{q['belief_name']}::{q.get('value', '')}"
    if "prefix" in q:
        return f"prefix:{q['prefix']}"
    if "belief_names" in q:
        return f"belief_names:{','.join(q['belief_names'])}"
    if "layer" in q:
        return f"layer:{q['layer']}"
    return "rollup"


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = mean(xs)
    my = mean(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=False))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in xs))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return float(num / (den_x * den_y))


def _open_category_hypotheses(case_id: str, belief):
    if not hasattr(belief, "probabilities"):
        return None
    if not isinstance(belief, (CategoricalBelief, OpenCategoricalBelief)):
        # Some benchmark recipes generate plain Gaussian beliefs.
        return None
    probs = belief.probabilities()
    if not probs or len(probs) < 2:
        return None
    ranked = sorted(probs.items(), key=lambda kv: -float(kv[1]))
    (a_label, a_prob), (b_label, b_prob) = ranked[:2]
    ph_a = derive_phase(0.0, f"{case_id}|{a_label}|{a_prob}")
    ph_b = derive_phase(0.0, f"{case_id}|{b_label}|{b_prob}")
    return (
        Hypothesis(
            label=str(a_label),
            amplitude=PhaseEncodedBelief.from_polar(float(a_prob), ph_a).amplitude,
            classical_weight=float(a_prob),
            eig=1.0,
        ),
        Hypothesis(
            label=str(b_label),
            amplitude=PhaseEncodedBelief.from_polar(float(b_prob), ph_b).amplitude,
            classical_weight=float(b_prob),
            eig=1.0,
        ),
    )


def _load_cases(fixture_path: Path, n: int) -> list[dict]:
    payload = json.loads(fixture_path.read_text())
    return list(payload["cases"])[:n]


def evaluate_config(cases: list[dict], modulation: InterferenceModulation) -> dict:
    n_correct = 0
    n_total = len(cases)
    questions: list[str] = []
    xs: list[float] = []
    ys: list[float] = []

    for case in cases:
        net = calib_runner.build_network(case)
        result = calib_runner.run_query(net, case["query"])
        expected = case["expected"]["state"]
        questions.append(_normalize_question(case))

        if result.state.value == expected:
            n_correct += 1

        query = case["query"]
        belief_name = query.get("belief_name")
        if not isinstance(belief_name, str):
            continue
        if belief_name not in net.beliefs:
            continue

        belief = net.beliefs[belief_name]
        eig_result = compute_eig(
            question=str(case.get("description", case["id"])), belief=belief, n_samples=12
        )
        base_eig = float(eig_result.value)

        hypotheses = _open_category_hypotheses(case["id"], belief)
        if hypotheses is None:
            continue
        h_a, h_b = hypotheses
        modulated, _meta = modulated_eig(
            h_a,
            h_b,
            question=str(case.get("description", case["id"])),
            base_eig=base_eig,
            modulation=modulation,
        )
        xs.append(base_eig)
        ys.append(modulated)

    q_diversity = len(set(questions)) / max(1, len(questions))
    corr = _pearson(xs, ys)
    return {
        "mode": modulation,
        "n_total": n_total,
        "n_answered": len(xs),
        "question_diversity": q_diversity,
        "eig_posterior_correlation": corr,
        "calibration_accuracy": n_correct / max(1, n_total),
    }


def main():
    fixture = Path("brain/benchmarks/calibration_v1.json")
    cases = _load_cases(fixture, n=30)
    configs = ["no_modulation", "legacy_constants", "real_interference", "random_factor"]
    rows = []
    for mode in configs:
        rows.append(evaluate_config(cases, mode))  # type: ignore[arg-type]

    out = Path("experiments/results/phase_modulation_ablation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
