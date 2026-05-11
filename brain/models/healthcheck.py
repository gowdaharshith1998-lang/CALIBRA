"""Model health helpers for local model summaries."""

from __future__ import annotations

from datetime import datetime, timezone

from .model_profile import ModelProfile


def model_ready_status(profile: ModelProfile) -> str:
    """Return a UI-friendly health status."""

    if profile.status in {"error", "unavailable"}:
        return "not_ready"
    if profile.status in {"loading"}:
        return "loading"
    return "ready"


def model_health_snapshot(profile: ModelProfile) -> dict:
    return {
        "id": profile.id,
        "name": profile.name,
        "status": profile.status,
        "ready_status": model_ready_status(profile),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


__all__ = ["model_ready_status", "model_health_snapshot"]
