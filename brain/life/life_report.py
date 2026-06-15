"""Utility helpers for life-cycle reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass(frozen=True)
class LifeReportEnvelope:
    generated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    payload: Any | None = None


def build_life_report(payload: Any) -> LifeReportEnvelope:
    return LifeReportEnvelope(payload=payload)
