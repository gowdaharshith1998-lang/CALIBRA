"""Storage policy controls for memory persistence."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, get_args

MemoryStorageMode = Literal["local_only", "cloud_sync", "hybrid", "never_store"]
MemorySensitivity = Literal["low", "medium", "high", "secret"]


@dataclass
class MemoryPolicy:
    storage_mode: MemoryStorageMode
    sensitivity: MemorySensitivity = "medium"
    user_approved: bool = False
    encrypted: bool = False
    expires_at: datetime | None = None
    reason: str = ""

    @staticmethod
    def _ensure_utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def __post_init__(self) -> None:
        if self.storage_mode not in set(get_args(MemoryStorageMode)):
            raise ValueError(f"invalid storage_mode: {self.storage_mode!r}")
        if self.sensitivity not in set(get_args(MemorySensitivity)):
            raise ValueError(f"invalid sensitivity: {self.sensitivity!r}")
        if self.expires_at is not None:
            self.expires_at = self._ensure_utc(self.expires_at)

    def is_expired(self, now: datetime | None = None) -> bool:
        expires_at = self._ensure_utc(self.expires_at)
        if expires_at is None:
            return False
        if now is None:
            now = datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        return now >= expires_at

    def can_store_locally(self) -> bool:
        if self.storage_mode == "never_store":
            return False
        if self.is_expired():
            return False
        if self.sensitivity == "secret" and self.storage_mode != "local_only":
            return False
        return self.storage_mode in {"local_only", "cloud_sync", "hybrid"}

    def can_sync_cloud(self) -> bool:
        if self.storage_mode not in {"cloud_sync", "hybrid"}:
            return False
        if self.is_expired():
            return False
        if self.sensitivity == "secret":
            return False
        if not self.user_approved:
            return False
        return True

    def requires_approval(self) -> bool:
        if self.storage_mode == "never_store":
            return False
        if self.is_expired():
            return False
        if self.sensitivity == "secret" and self.storage_mode != "local_only":
            return True
        if self.storage_mode in {"cloud_sync", "hybrid"} and not self.user_approved:
            return True
        return False
