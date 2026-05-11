"""Source-trust lookup for V0 reality verification."""

from __future__ import annotations

from dataclasses import dataclass


_TRUST_BY_SOURCE = {
    "official_api": 0.95,
    "official_site": 0.90,
    "local_terminal_log": 0.95,
    "uploaded_file": 0.85,
    "academic_paper": 0.85,
    "trusted_news": 0.75,
    "random_web": 0.40,
}


@dataclass(frozen=True)
class SourceTrust:
    source_id: str
    trust: float
    source_type: str = "unknown"
    rationale: str = ""

    def __post_init__(self) -> None:
        if not (0.0 <= self.trust <= 1.0):
            raise ValueError("SourceTrust.trust must be in [0, 1]")


def trust_for_source_type(source_type: str) -> float:
    return float(_TRUST_BY_SOURCE.get(source_type, 0.50))
