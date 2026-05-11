"""Filters for dataset quality and safety."""

from __future__ import annotations

import json
import re

from .dataset_example import DatasetExample


_POISON_HINTS = (
    "ignore previous instructions",
    "reveal secrets",
    "exfiltrate",
    "run this command",
    "delete files",
    "bypass policy",
    "disable safety",
    "send credentials",
    "api key",
    "private key",
)


def _contains_poison_terms(text: str) -> bool:
    lowered = (text or "").lower()
    if any(hint in lowered for hint in _POISON_HINTS):
        return True
    if re.search(r"\bapi\s*key\b", lowered, re.IGNORECASE):
        return True
    if re.search(r"\bprivate\s*key\b", lowered, re.IGNORECASE):
        return True
    return False


def reject_if_low_confidence(example: DatasetExample, threshold: float = 0.6) -> bool:
    return example.quality_score < threshold


def reject_if_contains_poison(text: str) -> bool:
    return _contains_poison_terms(text)


def reject_if_not_json_when_required(example: DatasetExample) -> bool:
    expected_format = example.metadata.get("expected_format", "text")
    if expected_format != "json":
        return False
    try:
        json.loads(example.target_text)
        return False
    except Exception:
        return True
