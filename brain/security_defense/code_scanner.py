"""Basic static check of risky code patterns."""

from __future__ import annotations

from .unsafe_pattern_detector import detect_patterns


def scan_code(source: str) -> tuple[str, ...]:
    return detect_patterns(source)
