"""Manifest models and serialization helpers for local model hubs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any


_ALLOWED_STATUSES = {
    "available",
    "active",
    "inactive",
    "downloaded",
    "downloading",
    "not_downloaded",
    "unavailable",
    "error",
}


def _normalize_status(status: str) -> str:
    normalized = (status or "not_downloaded").strip().lower()
    if normalized not in _ALLOWED_STATUSES:
        raise ValueError(f"invalid status: {status!r}")
    return normalized


def _normalize_time(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class LocalModelManifest:
    id: str
    name: str
    provider: str
    source: str
    model_id: str
    local_path: str | None
    quantization: str | None
    size_label: str
    capabilities: tuple[str, ...]
    status: str
    downloaded_at: datetime | None
    active: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("LocalModelManifest.id must be non-empty")
        if not self.name.strip():
            raise ValueError("LocalModelManifest.name must be non-empty")
        if not self.provider.strip():
            raise ValueError("LocalModelManifest.provider must be non-empty")
        if not self.source.strip():
            raise ValueError("LocalModelManifest.source must be non-empty")
        if not self.model_id.strip():
            raise ValueError("LocalModelManifest.model_id must be non-empty")
        if not self.size_label.strip():
            raise ValueError("LocalModelManifest.size_label must be non-empty")
        if not self.capabilities:
            raise ValueError("LocalModelManifest.capabilities must not be empty")

        object.__setattr__(self, "capabilities", tuple(sorted(set(self.capabilities))))
        object.__setattr__(self, "status", _normalize_status(self.status))
        object.__setattr__(self, "downloaded_at", _normalize_time(self.downloaded_at))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["downloaded_at"] = (
            self.downloaded_at.isoformat() if self.downloaded_at is not None else None
        )
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LocalModelManifest":
        if not isinstance(payload, dict):
            raise TypeError("payload must be dict")
        raw_dt = payload.get("downloaded_at")
        downloaded_at = None
        if raw_dt:
            downloaded_at = datetime.fromisoformat(raw_dt)
        return cls(
            id=payload["id"],
            name=payload["name"],
            provider=payload["provider"],
            source=payload["source"],
            model_id=payload["model_id"],
            local_path=payload.get("local_path"),
            quantization=payload.get("quantization"),
            size_label=payload["size_label"],
            capabilities=tuple(payload["capabilities"]),
            status=payload.get("status", "not_downloaded"),
            downloaded_at=downloaded_at,
            active=bool(payload.get("active")),
            metadata=dict(payload.get("metadata", {})),
        )

    def normalize_path(self) -> str | None:
        return self.local_path.strip() if self.local_path else None

    def activate(self) -> "LocalModelManifest":
        return replace(self, active=True, status="active")

    def deactivate(self) -> "LocalModelManifest":
        return replace(self, active=False, status="downloaded" if self.local_path else "not_downloaded")

    def set_downloaded(self, local_path: str | None) -> "LocalModelManifest":
        downloaded_at = datetime.now(timezone.utc)
        return replace(
            self,
            status="downloaded",
            local_path=local_path,
            downloaded_at=downloaded_at,
        )

    def set_error(self, message: str) -> "LocalModelManifest":
        metadata = dict(self.metadata or {})
        metadata["error"] = message
        return replace(self, status="error", metadata=metadata)


def serialize_many(manifests: tuple[LocalModelManifest, ...]) -> str:
    return json.dumps([m.to_dict() for m in manifests], indent=2, sort_keys=True)


def deserialize_many(raw: str) -> tuple[LocalModelManifest, ...]:
    payload = json.loads(raw or "[]")
    if not isinstance(payload, list):
        raise ValueError("model manifest payload must be a list")
    return tuple(LocalModelManifest.from_dict(item) for item in payload)


__all__ = [
    "LocalModelManifest",
    "deserialize_many",
    "serialize_many",
]
