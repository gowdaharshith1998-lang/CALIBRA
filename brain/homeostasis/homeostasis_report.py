"""Homeostasis report model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .signals import HomeostasisSignal


@dataclass
class HomeostasisReport:
    id: str
    created_at: datetime
    signals: tuple[HomeostasisSignal, ...]
    recommended_actions: tuple[str, ...]


__all__ = ["HomeostasisReport"]
