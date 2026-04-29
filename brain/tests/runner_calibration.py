"""
Tests for calibrated ignorance (Path A — anti-hallucination layer).

Stage 3: Categorical (Dirichlet) belief query logic added on top of Stage 2.
Stage 2 invariants (Gaussian branches, type validation, network resolution)
remain in place as regression coverage.

NOTE — Stage 5 design issue surfaced during Stage 3:
The CategoricalBelief.confidence() formula is entropy-based for multi-category
beliefs (1 - normalized_entropy), which conflates "concentrated distribution"
with "lots of evidence". A 91/9 split with 23 observations registers as mid-
confidence (≈0.574) even though there's plenty of evidence. The Gaussian
formula (tau / (tau + 1)) is purely sample-size driven. This semantic mismatch
needs to be addressed in Stage 5 when we tune thresholds against a benchmark.
Possible fix: blend entropy with total_alpha, or use total_alpha / (total_alpha
+ N_categories) as confidence. Test fixtures here are designed to exercise
the actual decision branches given the existing formula, not to mask the issue.
"""

from __future__ import annotations
import math
import sys
import inspect
from pathlib import Path

# Make brain importable from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.calibration import (
    KnowledgeState,
    CalibrationResult,
    calibrated_query,
    CONFIDENCE_FLOOR,
    CONFIDENCE_CEILING,
    HIGH_SURPRISE_THRESHOLD,
    LOW_PROBABILITY_THRESHOLD,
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
# Group 1: KnowledgeState enum (Stage 1 regression)
# ─────────────────────────────────────────────────────────────────
print("=" * 70)
print("CALIBRATION — STAGE 3: GAUSSIAN + CATEGORICAL QUERY LOGIC")
print("=" * 70)
print()
print("Group 1 — Enum:")

check(KnowledgeState.KNOW.value == "KNOW", "KnowledgeState.KNOW exists")
check(KnowledgeState.UNCERTAIN.value == "UNCERTAIN", "KnowledgeState.UNCERTAIN exists")
check(KnowledgeState.UNKNOWN.value == "UNKNOWN", "KnowledgeState.UNKNOWN exists")
check(
    len(list(KnowledgeState)) == 3,
    f"Exactly 3 enum members (got {len(list(KnowledgeState))})"
)
check(KnowledgeState.KNOW != KnowledgeState.UNCERTAIN, "Members are distinct")


# ─────────────────────────────────────────────────────────────────
# Group 2: CalibrationResult dataclass (Stage 1 regression)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 2 — Dataclass:")

result = CalibrationResult(
    state=KnowledgeState.KNOW,
    confidence=0.85,
    surprise=0.5,
    free_energy=2.1,
    reasoning="strong evidence, claim agrees",
)
check(result.state == KnowledgeState.KNOW, "Constructed with state field")
check(result.confidence == 0.85, "Constructed with confidence field")
check(result.surprise == 0.5, "Constructed with surprise field")
check(result.free_energy == 2.1, "Constructed with free_energy field")
check(
    result.reasoning == "strong evidence, claim agrees",
    "Constructed with reasoning field"
)

repr_str = repr(result)
check("KNOW" in repr_str and "0.85" in repr_str, f"Readable repr: {repr_str}")

result_nan = CalibrationResult(
    state=KnowledgeState.UNKNOWN,
    confidence=0.0,
    surprise=float("nan"),
    free_energy=0.0,
    reasoning="no belief found",
)
check("—" in repr(result_nan), f"NaN surprise renders as em-dash: {repr(result_nan)}")


# ─────────────────────────────────────────────────────────────────
# Group 3: Threshold constants (Stage 1+3 regression)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 3 — Thresholds:")

check(
    0.0 < CONFIDENCE_FLOOR < CONFIDENCE_CEILING < 1.0,
    f"Confidence thresholds ordered: 0 < {CONFIDENCE_FLOOR} < {CONFIDENCE_CEILING} < 1"
)
check(HIGH_SURPRISE_THRESHOLD > 0, f"Surprise threshold positive: {HIGH_SURPRISE_THRESHOLD}")
check(
    0.0 < LOW_PROBABILITY_THRESHOLD < 1.0,
    f"Posterior threshold in (0, 1): {LOW_PROBABILITY_THRESHOLD}"
)


# ─────────────────────────────────────────────────────────────────
# Group 4: API signature (Stage 1 regression — params + defaults)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 4 — API signature:")

sig = inspect.signature(calibrated_query)
params = list(sig.parameters.keys())
check(
    params == ["network", "belief_name", "value"],
    f"Signature is (network, belief_name, value): {params}"
)
check(sig.parameters["value"].default is None, "value parameter defaults to None")


# ─────────────────────────────────────────────────────────────────
# Group 5: Branch 1 — belief doesn't exist (Stage 2)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 5 — Branch 1 (missing belief):")

net = BeliefNetwork()

r = calibrated_query(net, "ghost")
check(r.state == KnowledgeState.UNKNOWN, "Missing belief, topic query → UNKNOWN")
check(r.confidence == 0.0, f"Missing belief confidence == 0.0 (got {r.confidence})")
check(math.isnan(r.surprise), f"Missing belief surprise is NaN (got {r.surprise})")
check(r.free_energy == 0.0, f"Missing belief free_energy == 0.0 (got {r.free_energy})")
check("ghost" in r.reasoning, f"Reasoning names the belief: {r.reasoning!r}")

r = calibrated_query(net, "ghost", value=42.0)
check(
    r.state == KnowledgeState.UNKNOWN,
    "Missing belief, claim query → UNKNOWN (value ignored)"
)


# ─────────────────────────────────────────────────────────────────
# Group 6: Branch 2 (Gaussian) — empty belief (Stage 2)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 6 — Branch 2 Gaussian (empty belief, n_updates=0):")

net = BeliefNetwork()
b_empty = Belief(name="empty")
net.add_belief(b_empty)

r = calibrated_query(net, "empty")
check(r.state == KnowledgeState.UNKNOWN, "Empty Gaussian, topic query → UNKNOWN")
check(math.isnan(r.surprise), "Empty Gaussian surprise is NaN (topic mode)")
check("n_updates=0" in r.reasoning, f"Reasoning mentions n_updates=0: {r.reasoning!r}")
check(math.isfinite(r.free_energy), f"Empty Gaussian free_energy is finite: {r.free_energy}")

r = calibrated_query(net, "empty", value=5.0)
check(
    r.state == KnowledgeState.UNKNOWN,
    "Empty Gaussian, claim query → UNKNOWN (n_updates=0 dominates)"
)
check(math.isnan(r.surprise), "Empty Gaussian claim still has NaN surprise")


# ─────────────────────────────────────────────────────────────────
# Group 7: Topic queries (Gaussian) by confidence band (Stage 2)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 7 — Topic queries (Gaussian) by confidence band:")

net = BeliefNetwork()
b_low = Belief(name="low")
b_low.update(10.0, evidence_precision=0.3)
net.add_belief(b_low)
r = calibrated_query(net, "low")
check(r.confidence <= CONFIDENCE_FLOOR, f"Low Gaussian confidence ({r.confidence:.3f}) <= FLOOR")
check(r.state == KnowledgeState.UNKNOWN, "Topic + low Gaussian conf → UNKNOWN")
check(math.isnan(r.surprise), "Topic Gaussian surprise is NaN")

net = BeliefNetwork()
b_mid = Belief(name="mid")
b_mid.update(10.0, evidence_precision=1.0)
net.add_belief(b_mid)
r = calibrated_query(net, "mid")
check(
    CONFIDENCE_FLOOR < r.confidence < CONFIDENCE_CEILING,
    f"Mid Gaussian confidence ({r.confidence:.3f}) in (FLOOR, CEILING)"
)
check(r.state == KnowledgeState.UNCERTAIN, "Topic + mid Gaussian conf → UNCERTAIN")
check(math.isnan(r.surprise), "Topic Gaussian surprise is NaN")

net = BeliefNetwork()
b_high = Belief(name="high")
b_high.update(10.0, evidence_precision=3.0)
net.add_belief(b_high)
r = calibrated_query(net, "high")
check(r.confidence >= CONFIDENCE_CEILING, f"High Gaussian confidence ({r.confidence:.3f}) >= CEILING")
check(r.state == KnowledgeState.KNOW, "Topic + high Gaussian conf → KNOW")
check(math.isnan(r.surprise), "Topic Gaussian surprise is NaN")


# ─────────────────────────────────────────────────────────────────
# Group 8: Claim queries (Gaussian) by confidence × surprise (Stage 2)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 8 — Claim queries (Gaussian) by confidence × surprise:")

net = BeliefNetwork()
b_conf = Belief(name="age")
for _ in range(20):
    b_conf.update(30.0, evidence_precision=1.0)
net.add_belief(b_conf)

r = calibrated_query(net, "age", value=30.0)
check(r.state == KnowledgeState.KNOW, "Gaussian: high conf + agreeing → KNOW")
check(math.isfinite(r.surprise), f"Gaussian claim surprise finite: {r.surprise}")
check(
    r.surprise <= HIGH_SURPRISE_THRESHOLD,
    f"Agreeing surprise ({r.surprise:.3f}) <= threshold"
)

r = calibrated_query(net, "age", value=200.0)
check(r.state == KnowledgeState.UNKNOWN, "Gaussian: high conf + contradicting → UNKNOWN")
check(
    r.surprise > HIGH_SURPRISE_THRESHOLD,
    f"Contradicting surprise ({r.surprise:.3f}) > threshold"
)
check("contradicts" in r.reasoning, f"Reasoning mentions contradiction: {r.reasoning!r}")

net = BeliefNetwork()
b_mid = Belief(name="mid_claim")
b_mid.update(10.0, evidence_precision=1.0)
net.add_belief(b_mid)
r = calibrated_query(net, "mid_claim", value=10.0)
check(r.state == KnowledgeState.UNCERTAIN, "Gaussian: mid conf + claim → UNCERTAIN")
check(math.isfinite(r.surprise), "Gaussian mid claim surprise finite")

net = BeliefNetwork()
b_low = Belief(name="low_claim")
b_low.update(10.0, evidence_precision=0.3)
net.add_belief(b_low)
r = calibrated_query(net, "low_claim", value=10.0)
check(r.state == KnowledgeState.UNKNOWN, "Gaussian: low conf + claim → UNKNOWN")
check(math.isfinite(r.surprise), "Gaussian low claim surprise finite")

r = calibrated_query(net, "low_claim", value=10)
check(r.state == KnowledgeState.UNKNOWN, "Int value cast to float, no error")


# ─────────────────────────────────────────────────────────────────
# Group 9: Type validation + network resolution (Gaussian) — Stage 2
# Group 9a (NotImplementedError on Categorical) is removed — Stage 3 makes
# Categorical queries work, so that test is obsolete. Categorical coverage
# is in Groups 10-13 below.
# ─────────────────────────────────────────────────────────────────
print()
print("Group 9 — Gaussian type validation + network resolution:")

net = BeliefNetwork()
b = Belief(name="num_belief")
b.update(5.0, evidence_precision=1.0)
net.add_belief(b)
try:
    calibrated_query(net, "num_belief", value="not a number")
    check(False, "String value on Gaussian should raise TypeError")
except TypeError as e:
    check(True, f"String value raises TypeError: {e}")
except Exception as e:
    check(False, f"Wrong exception: {type(e).__name__}: {e}")

hnet = HierarchicalNetwork()
hb = Belief(name="hbelief")
for _ in range(10):
    hb.update(7.0, evidence_precision=1.0)
hnet.add_memory(hb)
r = calibrated_query(hnet, "hbelief")
check(
    r.state == KnowledgeState.KNOW,
    "HierarchicalNetwork (Gaussian) resolves → KNOW"
)
check(math.isfinite(r.confidence), f"H-net Gaussian confidence finite: {r.confidence:.3f}")

r = calibrated_query(hnet, "hbelief", value=7.0)
check(r.state == KnowledgeState.KNOW, "H-net (Gaussian) + agreeing claim → KNOW")

class FakeNetwork:
    pass

try:
    calibrated_query(FakeNetwork(), "anything")
    check(False, "Unknown network type should raise TypeError")
except TypeError as e:
    check(True, f"Unknown network type raises TypeError: {e}")
except Exception as e:
    check(False, f"Wrong exception: {type(e).__name__}: {e}")


# ─────────────────────────────────────────────────────────────────
# Group 10: Branch 2 (Categorical) — empty belief — Stage 3 NEW
# ─────────────────────────────────────────────────────────────────
print()
print("Group 10 — Branch 2 Categorical (empty belief, n_updates=0):")

net = BeliefNetwork()
b_cat_empty = CategoricalBelief(name="empty_cat")
net.add_belief(b_cat_empty)

r = calibrated_query(net, "empty_cat")
check(r.state == KnowledgeState.UNKNOWN, "Empty Categorical, topic → UNKNOWN")
check(math.isnan(r.surprise), "Empty Categorical surprise is NaN (topic)")
check("n_updates=0" in r.reasoning, f"Reasoning mentions n_updates=0: {r.reasoning!r}")
check(math.isfinite(r.free_energy), f"Empty Categorical free_energy finite: {r.free_energy}")

r = calibrated_query(net, "empty_cat", value="anything")
check(r.state == KnowledgeState.UNKNOWN, "Empty Categorical, claim → UNKNOWN")


# ─────────────────────────────────────────────────────────────────
# Group 11: Topic queries (Categorical) by confidence band — Stage 3 NEW
# ─────────────────────────────────────────────────────────────────
print()
print("Group 11 — Topic queries (Categorical) by confidence band:")

# LOW confidence: uniform-ish distribution (alphas [2,2,2] → max entropy → conf=0)
net = BeliefNetwork()
b_cat_low = CategoricalBelief(name="cat_low")
b_cat_low.update("a")
b_cat_low.update("b")
b_cat_low.update("c")
net.add_belief(b_cat_low)
r = calibrated_query(net, "cat_low")
check(r.confidence <= CONFIDENCE_FLOOR, f"Low Cat confidence ({r.confidence:.3f}) <= FLOOR")
check(r.state == KnowledgeState.UNKNOWN, "Topic + low Cat conf → UNKNOWN")
check(math.isnan(r.surprise), "Topic Cat surprise is NaN")

# MID confidence: 20 sunny + 1 rainy → conf ≈ 0.574
net = BeliefNetwork()
b_cat_mid = CategoricalBelief(name="cat_mid_topic")
for _ in range(20):
    b_cat_mid.update("sunny")
b_cat_mid.update("rainy")
net.add_belief(b_cat_mid)
r = calibrated_query(net, "cat_mid_topic")
check(
    CONFIDENCE_FLOOR < r.confidence < CONFIDENCE_CEILING,
    f"Mid Cat confidence ({r.confidence:.3f}) in band"
)
check(r.state == KnowledgeState.UNCERTAIN, "Topic + mid Cat conf → UNCERTAIN")
check(math.isnan(r.surprise), "Topic Cat surprise is NaN")

# HIGH confidence: single category → conf=1.0 (sample-size path)
net = BeliefNetwork()
b_cat_high = CategoricalBelief(name="cat_high")
for _ in range(20):
    b_cat_high.update("only")
net.add_belief(b_cat_high)
r = calibrated_query(net, "cat_high")
check(r.confidence >= CONFIDENCE_CEILING, f"High Cat confidence ({r.confidence:.3f}) >= CEILING")
check(r.state == KnowledgeState.KNOW, "Topic + high Cat conf → KNOW")
check(math.isnan(r.surprise), "Topic Cat surprise is NaN")


# ─────────────────────────────────────────────────────────────────
# Group 12: Claim queries (Categorical) — Stage 3 NEW
# ─────────────────────────────────────────────────────────────────
print()
print("Group 12 — Claim queries (Categorical) by confidence × posterior:")

# Build very confident skewed belief: 100 sunny + 1 rainy
# alphas: [101, 2], p_rainy ≈ 0.019, conf ≈ 0.864
net = BeliefNetwork()
b_skewed = CategoricalBelief(name="weather_skew")
for _ in range(100):
    b_skewed.update("sunny")
b_skewed.update("rainy")
net.add_belief(b_skewed)

# 12a: high conf + majority claim → KNOW
r = calibrated_query(net, "weather_skew", value="sunny")
check(r.state == KnowledgeState.KNOW, "Cat: high conf + majority claim → KNOW")
check(r.confidence >= CONFIDENCE_CEILING, f"Confidence above CEILING: {r.confidence:.3f}")
check(math.isfinite(r.surprise), f"Cat majority surprise finite: {r.surprise:.3f}")

# 12b: high conf + minority claim → UNKNOWN (brain disagrees)
r = calibrated_query(net, "weather_skew", value="rainy")
check(r.state == KnowledgeState.UNKNOWN, "Cat: high conf + minority claim → UNKNOWN")
check(
    "low posterior" in r.reasoning or "disagrees" in r.reasoning,
    f"Reasoning mentions disagreement: {r.reasoning!r}"
)
check(math.isfinite(r.surprise), f"Cat minority surprise finite: {r.surprise:.3f}")

# 12c: high conf + unknown category (never observed) → UNKNOWN, surprise=inf
r = calibrated_query(net, "weather_skew", value="snowy")
check(r.state == KnowledgeState.UNKNOWN, "Cat: high conf + unknown cat → UNKNOWN")
check(math.isinf(r.surprise), f"Unknown cat surprise is inf: {r.surprise}")

# 12d: mid conf + any claim → UNCERTAIN (regardless of which category)
net = BeliefNetwork()
b_cat_mid_claim = CategoricalBelief(name="cat_mid_claim")
for _ in range(20):
    b_cat_mid_claim.update("sunny")
b_cat_mid_claim.update("rainy")  # alphas [21, 2], conf ≈ 0.574
net.add_belief(b_cat_mid_claim)
r = calibrated_query(net, "cat_mid_claim", value="rainy")
check(r.state == KnowledgeState.UNCERTAIN, "Cat: mid conf + claim → UNCERTAIN")
check(math.isfinite(r.surprise), "Cat mid claim surprise finite")

# 12e: low conf + any claim → UNKNOWN
net = BeliefNetwork()
b_cat_low_claim = CategoricalBelief(name="cat_low_claim")
b_cat_low_claim.update("a")
b_cat_low_claim.update("b")
b_cat_low_claim.update("c")
net.add_belief(b_cat_low_claim)
r = calibrated_query(net, "cat_low_claim", value="a")
check(r.state == KnowledgeState.UNKNOWN, "Cat: low conf + claim → UNKNOWN")


# ─────────────────────────────────────────────────────────────────
# Group 13: Categorical type validation + HierarchicalNetwork — Stage 3 NEW
# ─────────────────────────────────────────────────────────────────
print()
print("Group 13 — Categorical type validation + HierarchicalNetwork:")

# 13a: int value on categorical raises TypeError
net = BeliefNetwork()
b_cat = CategoricalBelief(name="cat_typed")
b_cat.update("foo")
net.add_belief(b_cat)
try:
    calibrated_query(net, "cat_typed", value=42)
    check(False, "Int value on categorical should raise TypeError")
except TypeError as e:
    check(True, f"Int on Cat raises TypeError: {e}")
except Exception as e:
    check(False, f"Wrong exception: {type(e).__name__}: {e}")

# 13b: float value on categorical raises TypeError
try:
    calibrated_query(net, "cat_typed", value=3.14)
    check(False, "Float value on categorical should raise TypeError")
except TypeError as e:
    check(True, f"Float on Cat raises TypeError: {e}")
except Exception as e:
    check(False, f"Wrong exception: {type(e).__name__}: {e}")

# 13c: HierarchicalNetwork with categorical belief — topic query
hnet = HierarchicalNetwork()
h_cat = CategoricalBelief(name="hcat")
for _ in range(20):
    h_cat.update("foo")
hnet.add_memory(h_cat)
r = calibrated_query(hnet, "hcat")
check(r.state == KnowledgeState.KNOW, "HierarchicalNetwork + Cat topic → KNOW")
check(math.isfinite(r.confidence), f"H-net Cat confidence finite: {r.confidence:.3f}")

# 13d: HierarchicalNetwork + cat agreeing claim
r = calibrated_query(hnet, "hcat", value="foo")
check(r.state == KnowledgeState.KNOW, "HierarchicalNetwork + Cat agreeing claim → KNOW")


# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print(f"Results: {passed} passed, {failed} failed")
print("=" * 70)
sys.exit(0 if failed == 0 else 1)
