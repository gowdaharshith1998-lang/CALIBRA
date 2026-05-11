"""Freshness model for reality-bound facts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal


FreshnessClass = Literal[
    "static",
    "slow",
    "active",
    "live",
    "streaming",
    "project_state",
]


_DEFAULT_EXPIRY_SECONDS = {
    "static": None,
    "slow": 180 * 24 * 60 * 60,
    "active": 7 * 24 * 60 * 60,
    "live": 60,
    "streaming": 5,
    "project_state": None,
}


def default_expiry_seconds(freshness: str) -> int | None:
    return _DEFAULT_EXPIRY_SECONDS.get(freshness)


def is_expired(observed_at: datetime, freshness: str, *, now: datetime | None = None) -> bool:
    expiry = default_expiry_seconds(freshness)
    if expiry is None:
        return False
    current = now or datetime.now(timezone.utc)
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    return (current - observed_at).total_seconds() > expiry
