"""Heuristic sensitivity classifier for memory text."""

from __future__ import annotations

import re

from brain.storage import MemorySensitivity


class SensitivityClassifier:
    _SECRET_PATTERNS = [
        re.compile(r"\b(sk-|pk-|api[_-]?key|private[_-]?key|token)\b", re.IGNORECASE),
        re.compile(r"password", re.IGNORECASE),
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ]

    _HIGH_TERMS = {
        "legal",
        "medical",
        "health",
        "bank",
        "address",
    }

    _LOW_TERMS = {
        "build",
        "feature",
        "project",
        "refactor",
        "test",
        "pytest",
        "bug",
        "agent",
        "file",
        "module",
    }

    def classify(self, text: str) -> MemorySensitivity:
        lowered = text.lower()
        for pattern in self._SECRET_PATTERNS:
            if pattern.search(lowered):
                return "secret"

        if any(term in lowered for term in self._HIGH_TERMS):
            return "high"

        if any(term in lowered for term in self._LOW_TERMS):
            return "low"

        return "medium"
