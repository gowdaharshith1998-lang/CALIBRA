"""
Tests for textbook variational free energy (Stage 4 of Phase 1 fix).

Locks in the directional invariants verified manually after Stage 4:
- Lower F = better (well-supported by evidence)
- Helper math (digamma, KL) is correct on known values
- F = 0 for uninformative beliefs
- Type errors raise correctly

These tests guard against regression. The old commitment_score functions
are tested in test_inference.py — those still pass unchanged.
"""

from __future__ import annotations
import math
import sys
from pathlib import Path

# Make brain importable from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.inference import (
    belief_free_energy_proper,
    total_free_energy_proper,
    free_energy_breakdown_proper,
    _digamma,
    _kl_gaussian,
    _kl_dirichlet,
)


passed = 0
failed = 0


def check(condition, label):
    global passed, failed
    if condition:
        print(f"  ✓ {label}")
        passed += 1
    else:
        print(f"  ✗ FAIL: {label}")
        failed += 1


# ─────────────────────────────────────────────────────────────────
# Group 1: helper math
# ─────────────────────────────────────────────────────────────────
print("=" * 70)
print("FREE ENERGY (PROPER) — HELPER MATH")
print("=" * 70)

# digamma at known values (https://en.wikipedia.org/wiki/Digamma_function)
EULER_MASCHERONI = 0.5772156649015329
check(
    abs(_digamma(1.0) + EULER_MASCHERONI) < 1e-6,
    f"digamma(1) = {_digamma(1.0):.6f} matches -gamma (Euler-Mascheroni)"
)
check(
    abs(_digamma(2.0) - (1.0 - EULER_MASCHERONI)) < 1e-6,
    f"digamma(2) = {_digamma(2.0):.6f} matches 1 - gamma"
)
check(
    abs(_digamma(10.0) - 2.251752589066721) < 1e-6,
    f"digamma(10) = {_digamma(10.0):.6f} matches reference"
)

# digamma raises on bad input
try:
    _digamma(0.0)
    check(False, "digamma(0) should raise ValueError")
except ValueError:
    check(True, "digamma(0) correctly raises ValueError")

try:
    _digamma(-1.0)
    check(False, "digamma(-1) should raise ValueError")
except ValueError:
    check(True, "digamma(-1) correctly raises ValueError")

# KL(p || p) = 0 (Gaussian)
kl_gg = _kl_gaussian(10.0, 5.0, 10.0, 5.0)
check(abs(kl_gg) < 1e-9, f"KL(N(10,5) || N(10,5)) = {kl_gg:.2e} ≈ 0")

# KL(p || p) = 0 (Dirichlet)
alphas = {"a": 5.0, "b": 3.0, "c": 2.0}
kl_dd = _kl_dirichlet(alphas, alphas)
check(abs(kl_dd) < 1e-9, f"KL(Dir({alphas}) || Dir(same)) = {kl_dd:.2e} ≈ 0")

# KL(Gaussian) is non-negative for genuine differences
kl_diff = _kl_gaussian(20.0, 5.0, 10.0, 5.0)
check(kl_diff > 0, f"KL between different gaussians > 0: {kl_diff:.4f}")

# KL grows with distance (Gaussian)
kl_near = _kl_gaussian(11.0, 5.0, 10.0, 5.0)
kl_far = _kl_gaussian(20.0, 5.0, 10.0, 5.0)
check(kl_far > kl_near, f"KL grows with mu distance: near={kl_near:.4f} < far={kl_far:.4f}")

# KL is asymmetric (it's a divergence, not a distance)
kl_ab = _kl_gaussian(10.0, 5.0, 20.0, 1.0)
kl_ba = _kl_gaussian(20.0, 1.0, 10.0, 5.0)
check(abs(kl_ab - kl_ba) > 0.1, f"KL is asymmetric: KL(a||b)={kl_ab:.4f}, KL(b||a)={kl_ba:.4f}")


# ─────────────────────────────────────────────────────────────────
# Group 2: boundary conditions
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("FREE ENERGY (PROPER) — BOUNDARY CONDITIONS")
print("=" * 70)

# Empty Belief → F = 0
b = Belief(name="empty")
check(belief_free_energy_proper(b) == 0.0, f"F(empty Belief) = 0.0")

# Empty CategoricalBelief → F = 0
c = CategoricalBelief(name="empty_cat")
check(belief_free_energy_proper(c) == 0.0, f"F(empty CategoricalBelief) = 0.0")

# Bad type raises
try:
    belief_free_energy_proper("not a belief")
    check(False, "F on str should raise TypeError")
except TypeError:
    check(True, "F on bad type raises TypeError")

# Empty network → F = 0
net = BeliefNetwork()
check(total_free_energy_proper(net) == 0.0, f"Empty network: total F = 0.0")

# Network of empties → F = 0
net.add_belief(Belief(name="x"))
net.add_belief(CategoricalBelief(name="y"))
check(total_free_energy_proper(net) == 0.0, f"Network of empties: total F = 0.0")

# Bad network type raises
try:
    total_free_energy_proper("not a network")
    check(False, "total_F on str should raise TypeError")
except TypeError:
    check(True, "total_F on bad network type raises TypeError")


# ─────────────────────────────────────────────────────────────────
# Group 3: directional invariants — Gaussian
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("FREE ENERGY (PROPER) — DIRECTIONAL INVARIANTS (GAUSSIAN)")
print("=" * 70)

# Confirmed beats uncertain
b_confirmed = Belief(name="x")
for _ in range(3):
    b_confirmed.update(30.0, evidence_precision=1.0)
f_confirmed = belief_free_energy_proper(b_confirmed)

b_uncertain = Belief(name="x")
b_uncertain.update(30.0, evidence_precision=0.01)
f_uncertain = belief_free_energy_proper(b_uncertain)

check(
    f_confirmed < f_uncertain,
    f"Confirmed F={f_confirmed:.3f} < Uncertain F={f_uncertain:.3f}"
)

# More evidence drives F down
b_many = Belief(name="x")
for _ in range(20):
    b_many.update(30.0, evidence_precision=1.0)
f_many = belief_free_energy_proper(b_many)

b_few = Belief(name="x")
for _ in range(2):
    b_few.update(30.0, evidence_precision=1.0)
f_few = belief_free_energy_proper(b_few)

check(
    f_many < f_few,
    f"More evidence (20 obs) F={f_many:.3f} < few (2 obs) F={f_few:.3f}"
)

# Contradictory evidence drives F up dramatically
b_consistent = Belief(name="x")
for _ in range(5):
    b_consistent.update(30.0, evidence_precision=1.0)
f_consistent = belief_free_energy_proper(b_consistent)

b_contradictory = Belief(name="x")
for v in [30.0, 70.0, 30.0, 70.0, 30.0]:
    b_contradictory.update(v, evidence_precision=1.0)
f_contradictory = belief_free_energy_proper(b_contradictory)

check(
    f_consistent < f_contradictory,
    f"Consistent F={f_consistent:.3f} << Contradictory F={f_contradictory:.3f}"
)
check(
    f_contradictory > 100,
    f"Contradictory F={f_contradictory:.1f} reflects large surprise (>100)"
)


# ─────────────────────────────────────────────────────────────────
# Group 4: directional invariants — Categorical
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("FREE ENERGY (PROPER) — DIRECTIONAL INVARIANTS (CATEGORICAL)")
print("=" * 70)

# Concentrated categorical beats uncertain
c_concentrated = CategoricalBelief(name="lang")
for _ in range(10):
    c_concentrated.update("python")
f_cat_conc = belief_free_energy_proper(c_concentrated)

c_uncertain = CategoricalBelief(name="lang")
for cat in ["python", "rust", "javascript"]:
    c_uncertain.update(cat)
f_cat_unc = belief_free_energy_proper(c_uncertain)

check(
    f_cat_conc <= f_cat_unc,
    f"Concentrated cat F={f_cat_conc:.3f} <= Uncertain cat F={f_cat_unc:.3f}"
)

# Categoricals also detect contradiction (oscillating evidence)
c_consistent = CategoricalBelief(name="x")
for _ in range(10):
    c_consistent.update("a")
f_c_cons = belief_free_energy_proper(c_consistent)

c_oscillating = CategoricalBelief(name="x")
for _ in range(5):
    c_oscillating.update("a")
    c_oscillating.update("b")
f_c_osc = belief_free_energy_proper(c_oscillating)

check(
    f_c_cons <= f_c_osc,
    f"Consistent cat F={f_c_cons:.3f} <= Oscillating cat F={f_c_osc:.3f}"
)


# ─────────────────────────────────────────────────────────────────
# Group 5: network-level
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("FREE ENERGY (PROPER) — NETWORK LEVEL")
print("=" * 70)

# Total F = sum of breakdown
net = BeliefNetwork()
b1 = Belief(name="a")
b1.update(10.0, evidence_precision=1.0)
b1.update(10.0, evidence_precision=1.0)
b2 = Belief(name="b")
b2.update(20.0, evidence_precision=1.0)
net.add_belief(b1)
net.add_belief(b2)

total = total_free_energy_proper(net)
breakdown = free_energy_breakdown_proper(net)
check(
    abs(total - sum(breakdown.values())) < 1e-9,
    f"Total F ({total:.3f}) = sum(breakdown) ({sum(breakdown.values()):.3f})"
)
check(
    set(breakdown.keys()) == {"a", "b"},
    f"Breakdown has correct keys: {set(breakdown.keys())}"
)

# HierarchicalNetwork works
hier = HierarchicalNetwork()
hier.add_memory(Belief(name="event1"))
hier.add_concept(Belief(name="concept1"))
# HierarchicalNetwork.update_memory uses evidence_weight, not evidence_precision
hier.update_memory("event1", 30.0, evidence_weight=1.0)
hier.update_memory("event1", 30.0, evidence_weight=1.0)
total_hier = total_free_energy_proper(hier)
check(
    isinstance(total_hier, float),
    f"HierarchicalNetwork total F = {total_hier:.3f} (callable)"
)


# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print(f"Results: {passed} passed, {failed} failed")
print("=" * 70)
sys.exit(0 if failed == 0 else 1)
