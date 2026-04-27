"""
Tests for calibrated ignorance (Path A — anti-hallucination layer).

Stage 2: Gaussian belief query logic. All five decision branches plus
type validation, network resolution, and edge cases.

Stage 1 invariants (enum, dataclass, thresholds, API signature) still hold
and are re-tested here as regression coverage.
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
print("CALIBRATION — STAGE 2: GAUSSIAN QUERY LOGIC")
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
# Group 3: Threshold constants (Stage 1 regression)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 3 — Thresholds:")

check(
    0.0 < CONFIDENCE_FLOOR < CONFIDENCE_CEILING < 1.0,
    f"Confidence thresholds ordered: 0 < {CONFIDENCE_FLOOR} < {CONFIDENCE_CEILING} < 1"
)
check(HIGH_SURPRISE_THRESHOLD > 0, f"Surprise threshold positive: {HIGH_SURPRISE_THRESHOLD}")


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
# Group 5: Branch 1 — belief doesn't exist
# ─────────────────────────────────────────────────────────────────
print()
print("Group 5 — Branch 1 (missing belief):")

net = BeliefNetwork()

# Topic query on missing belief
r = calibrated_query(net, "ghost")
check(r.state == KnowledgeState.UNKNOWN, "Missing belief, topic query → UNKNOWN")
check(r.confidence == 0.0, f"Missing belief confidence == 0.0 (got {r.confidence})")
check(math.isnan(r.surprise), f"Missing belief surprise is NaN (got {r.surprise})")
check(r.free_energy == 0.0, f"Missing belief free_energy == 0.0 (got {r.free_energy})")
check("ghost" in r.reasoning, f"Reasoning names the belief: {r.reasoning!r}")

# Claim query on missing belief — same UNKNOWN result
r = calibrated_query(net, "ghost", value=42.0)
check(
    r.state == KnowledgeState.UNKNOWN,
    "Missing belief, claim query → UNKNOWN (value ignored)"
)


# ─────────────────────────────────────────────────────────────────
# Group 6: Branch 2 — belief exists, no evidence (n_updates=0)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 6 — Branch 2 (empty belief, n_updates=0):")

net = BeliefNetwork()
b_empty = Belief(name="empty")
net.add_belief(b_empty)

# Topic query
r = calibrated_query(net, "empty")
check(r.state == KnowledgeState.UNKNOWN, "Empty belief, topic query → UNKNOWN")
check(math.isnan(r.surprise), "Empty belief surprise is NaN (topic mode)")
check("n_updates=0" in r.reasoning, f"Reasoning mentions n_updates=0: {r.reasoning!r}")
check(math.isfinite(r.free_energy), f"Empty belief free_energy is finite: {r.free_energy}")

# Claim query — also UNKNOWN, same n_updates=0 short-circuit
r = calibrated_query(net, "empty", value=5.0)
check(
    r.state == KnowledgeState.UNKNOWN,
    "Empty belief, claim query → UNKNOWN (n_updates=0 dominates)"
)
check(math.isnan(r.surprise), "Empty belief claim still has NaN surprise (no evidence)")


# ─────────────────────────────────────────────────────────────────
# Group 7: Branches 3-4 — topic queries by confidence band
# ─────────────────────────────────────────────────────────────────
print()
print("Group 7 — Topic queries (value=None) by confidence band:")

# LOW confidence: tau ≈ 0.3 → conf ≈ 0.23 (below FLOOR 0.3)
net = BeliefNetwork()
b_low = Belief(name="low")
b_low.update(10.0, evidence_precision=0.3)
net.add_belief(b_low)
r = calibrated_query(net, "low")
check(r.confidence <= CONFIDENCE_FLOOR, f"Low fixture confidence ({r.confidence:.3f}) <= FLOOR")
check(r.state == KnowledgeState.UNKNOWN, "Topic + low confidence → UNKNOWN")
check(math.isnan(r.surprise), "Topic query surprise is NaN")

# MID confidence: tau ≈ 1.0 → conf = 0.5 (between FLOOR and CEILING)
net = BeliefNetwork()
b_mid = Belief(name="mid")
b_mid.update(10.0, evidence_precision=1.0)
net.add_belief(b_mid)
r = calibrated_query(net, "mid")
check(
    CONFIDENCE_FLOOR < r.confidence < CONFIDENCE_CEILING,
    f"Mid fixture confidence ({r.confidence:.3f}) in (FLOOR, CEILING)"
)
check(r.state == KnowledgeState.UNCERTAIN, "Topic + mid confidence → UNCERTAIN")
check(math.isnan(r.surprise), "Topic query surprise is NaN")

# HIGH confidence: tau ≈ 3.0 → conf = 0.75 (above CEILING 0.7)
net = BeliefNetwork()
b_high = Belief(name="high")
b_high.update(10.0, evidence_precision=3.0)
net.add_belief(b_high)
r = calibrated_query(net, "high")
check(r.confidence >= CONFIDENCE_CEILING, f"High fixture confidence ({r.confidence:.3f}) >= CEILING")
check(r.state == KnowledgeState.KNOW, "Topic + high confidence → KNOW")
check(math.isnan(r.surprise), "Topic query surprise is NaN")


# ─────────────────────────────────────────────────────────────────
# Group 8: Branch 5 — claim queries (value provided)
# ─────────────────────────────────────────────────────────────────
print()
print("Group 8 — Claim queries by confidence × surprise:")

# Build a high-confidence belief at mu≈10 (20 updates with precision 1.0)
net = BeliefNetwork()
b_conf = Belief(name="age")
for _ in range(20):
    b_conf.update(30.0, evidence_precision=1.0)
net.add_belief(b_conf)

# 8a: high confidence + agreeing claim → KNOW
r = calibrated_query(net, "age", value=30.0)
check(r.state == KnowledgeState.KNOW, "High conf + agreeing claim → KNOW")
check(math.isfinite(r.surprise), f"Claim surprise is finite: {r.surprise}")
check(
    r.surprise <= HIGH_SURPRISE_THRESHOLD,
    f"Agreeing claim surprise ({r.surprise:.3f}) <= threshold"
)

# 8b: high confidence + contradicting claim → UNKNOWN
r = calibrated_query(net, "age", value=200.0)
check(r.state == KnowledgeState.UNKNOWN, "High conf + contradicting claim → UNKNOWN")
check(
    r.surprise > HIGH_SURPRISE_THRESHOLD,
    f"Contradicting claim surprise ({r.surprise:.3f}) > threshold"
)
check("contradicts" in r.reasoning, f"Reasoning mentions contradiction: {r.reasoning!r}")

# 8c: mid confidence + any claim → UNCERTAIN
net = BeliefNetwork()
b_mid = Belief(name="mid_claim")
b_mid.update(10.0, evidence_precision=1.0)  # tau=1, conf=0.5
net.add_belief(b_mid)
r = calibrated_query(net, "mid_claim", value=10.0)
check(r.state == KnowledgeState.UNCERTAIN, "Mid conf + claim → UNCERTAIN")
check(math.isfinite(r.surprise), "Mid conf claim surprise still computed")

# 8d: low confidence + any claim → UNKNOWN
net = BeliefNetwork()
b_low = Belief(name="low_claim")
b_low.update(10.0, evidence_precision=0.3)  # tau=0.3, conf<FLOOR
net.add_belief(b_low)
r = calibrated_query(net, "low_claim", value=10.0)
check(r.state == KnowledgeState.UNKNOWN, "Low conf + claim → UNKNOWN")
check(math.isfinite(r.surprise), "Low conf claim surprise still computed")

# 8e: int value gets cast to float (no error)
r = calibrated_query(net, "low_claim", value=10)  # int, not float
check(r.state == KnowledgeState.UNKNOWN, "Int value cast to float, no error")


# ─────────────────────────────────────────────────────────────────
# Group 9: Type validation and network resolution
# ─────────────────────────────────────────────────────────────────
print()
print("Group 9 — Type validation:")

# 9a: CategoricalBelief raises NotImplementedError (Stage 3 territory)
net = BeliefNetwork()
cat = CategoricalBelief(name="cat_belief")
net.add_belief(cat)
try:
    calibrated_query(net, "cat_belief")
    check(False, "Categorical query should raise NotImplementedError")
except NotImplementedError as e:
    check(True, f"Categorical raises NotImplementedError: {e}")
except Exception as e:
    check(False, f"Wrong exception: {type(e).__name__}: {e}")

# 9b: string value on Gaussian raises TypeError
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

# 9c: HierarchicalNetwork resolves correctly
hnet = HierarchicalNetwork()
hb = Belief(name="hbelief")
for _ in range(10):
    hb.update(7.0, evidence_precision=1.0)
hnet.add_memory(hb)
r = calibrated_query(hnet, "hbelief")
check(
    r.state == KnowledgeState.KNOW,
    "HierarchicalNetwork resolves to inner BeliefNetwork → KNOW"
)
check(math.isfinite(r.confidence), f"H-net confidence finite: {r.confidence:.3f}")

# 9d: HierarchicalNetwork with claim query
r = calibrated_query(hnet, "hbelief", value=7.0)
check(r.state == KnowledgeState.KNOW, "H-net + agreeing claim → KNOW")

# 9e: Unknown network type raises TypeError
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
# Summary
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print(f"Results: {passed} passed, {failed} failed")
print("=" * 70)
sys.exit(0 if failed == 0 else 1)
