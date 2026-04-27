"""
Tests for calibrated ignorance (Path A — anti-hallucination layer).

Stage 1: Skeleton — verify the enum, dataclass, and API signature
exist and behave correctly. No real query logic yet (that's Stages 2+).
"""

from __future__ import annotations
import math
import sys
from pathlib import Path

# Make brain importable from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain.core.belief import Belief
from brain.core.network import BeliefNetwork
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
# Group 1: KnowledgeState enum
# ─────────────────────────────────────────────────────────────────
print("=" * 70)
print("CALIBRATION — STAGE 1 SKELETON")
print("=" * 70)
print()
print("Enum:")

check(KnowledgeState.KNOW.value == "KNOW", "KnowledgeState.KNOW exists")
check(KnowledgeState.UNCERTAIN.value == "UNCERTAIN", "KnowledgeState.UNCERTAIN exists")
check(KnowledgeState.UNKNOWN.value == "UNKNOWN", "KnowledgeState.UNKNOWN exists")
check(
    len(list(KnowledgeState)) == 3,
    f"Exactly 3 enum members (got {len(list(KnowledgeState))})"
)
check(
    KnowledgeState.KNOW != KnowledgeState.UNCERTAIN,
    "Members are distinct"
)


# ─────────────────────────────────────────────────────────────────
# Group 2: CalibrationResult dataclass
# ─────────────────────────────────────────────────────────────────
print()
print("Dataclass:")

# Construction with all fields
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

# Repr is readable
repr_str = repr(result)
check(
    "KNOW" in repr_str and "0.85" in repr_str,
    f"Readable repr: {repr_str}"
)

# NaN surprise renders as em-dash (topic query case)
result_nan = CalibrationResult(
    state=KnowledgeState.UNKNOWN,
    confidence=0.0,
    surprise=float("nan"),
    free_energy=0.0,
    reasoning="no belief found",
)
nan_repr = repr(result_nan)
check(
    "—" in nan_repr,
    f"NaN surprise renders as em-dash: {nan_repr}"
)


# ─────────────────────────────────────────────────────────────────
# Group 3: Threshold constants exist and are sane
# ─────────────────────────────────────────────────────────────────
print()
print("Thresholds:")

check(
    0.0 < CONFIDENCE_FLOOR < CONFIDENCE_CEILING < 1.0,
    f"Confidence thresholds ordered: 0 < {CONFIDENCE_FLOOR} < {CONFIDENCE_CEILING} < 1"
)
check(
    HIGH_SURPRISE_THRESHOLD > 0,
    f"Surprise threshold positive: {HIGH_SURPRISE_THRESHOLD}"
)


# ─────────────────────────────────────────────────────────────────
# Group 4: API signature — calibrated_query exists, raises NotImplementedError
# ─────────────────────────────────────────────────────────────────
print()
print("API signature:")

# Topic query (value=None)
net = BeliefNetwork()
b = Belief(name="test")
net.add_belief(b)

try:
    calibrated_query(net, "test")
    check(False, "Stage 1 should raise NotImplementedError on topic query")
except NotImplementedError:
    check(True, "Topic query raises NotImplementedError (expected for Stage 1)")
except Exception as e:
    check(False, f"Wrong exception type: {type(e).__name__}: {e}")

# Claim query (value=something)
try:
    calibrated_query(net, "test", value=42.0)
    check(False, "Stage 1 should raise NotImplementedError on claim query")
except NotImplementedError:
    check(True, "Claim query raises NotImplementedError (expected for Stage 1)")
except Exception as e:
    check(False, f"Wrong exception type: {type(e).__name__}: {e}")

# Default value=None works (no TypeError)
import inspect
sig = inspect.signature(calibrated_query)
params = list(sig.parameters.keys())
check(
    params == ["network", "belief_name", "value"],
    f"Signature is (network, belief_name, value): {params}"
)
check(
    sig.parameters["value"].default is None,
    "value parameter defaults to None"
)


# ─────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print(f"Results: {passed} passed, {failed} failed")
print("=" * 70)
sys.exit(0 if failed == 0 else 1)
