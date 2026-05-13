"""Hard-coded unsafe pattern detector for demos."""

from __future__ import annotations

_PATTERNS = (
    "eval(",
    "exec(",
    "rm -rf",
    "subprocess",
    "popen",
    "socket",
)


def detect_patterns(source: str) -> tuple[str, ...]:
    lowered = source.lower()
    return tuple(p for p in _PATTERNS if p in lowered)
