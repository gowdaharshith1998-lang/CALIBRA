"""Deterministic KV-cache bridge settings and validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class KVCachedBridge:
    enabled: bool = False
    dry_run: bool = True
    cache_namespace: str = "calibra_kv_cache"
    max_tokens: int = 4096
    ttl_seconds: int = 3600
    max_entry_bytes: int = 1_048_576
    model_id: str = ""
    backend_version: str = "1"
    serialization_format: str = "json"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ready(self) -> bool:
        """Shortcut mirroring the default safety gate."""
        return self.validate()

    def cache_key(self, prompt: str, *, model_id: str | None = None, **kwargs: Any) -> str:
        payload = {
            "namespace": self.cache_namespace,
            "model_id": model_id or self.model_id,
            "prompt": (prompt or "").strip(),
        }
        if kwargs:
            payload["metadata"] = dict(sorted(kwargs.items()))
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return f"{self.cache_namespace}:{self.backend_version}:{digest}"

    def estimate_entry_size(self, prompt: str, completion: str) -> int:
        """Estimate payload size for a cache entry in bytes."""
        payload = {
            "prompt": prompt,
            "completion": completion,
            "model_id": self.model_id,
        }
        return len(json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8"))

    def validate(self) -> bool:
        if not self.enabled:
            return True
        if self.max_tokens <= 0:
            return False
        if self.ttl_seconds < 0:
            return False
        if self.max_entry_bytes <= 0:
            return False
        if not self.cache_namespace.strip():
            return False
        if self.serialization_format not in {"json"}:
            return False
        return True

    def serialize(self, payload: dict[str, Any]) -> str:
        if self.serialization_format != "json":
            raise ValueError(f"unsupported serialization_format: {self.serialization_format!r}")
        return json.dumps(payload, sort_keys=True)

    def deserialize(self, raw: str) -> dict[str, Any]:
        if self.serialization_format != "json":
            raise ValueError(f"unsupported serialization_format: {self.serialization_format!r}")
        value = json.loads(raw)
        if isinstance(value, dict):
            return value
        raise TypeError("deserialized cache payload must be a dict")
