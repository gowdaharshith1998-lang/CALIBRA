"""Reporting utilities for model pull/activation/health actions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True)
class ModelHubReport:
    action: str
    model_id: str
    provider: str
    status: str
    message: str
    generated_at_utc: str

    @classmethod
    def build(cls, action: str, model_id: str, provider: str, status: str, message: str) -> "ModelHubReport":
        return cls(
            action=action,
            model_id=model_id,
            provider=provider,
            status=status,
            message=message,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
        )

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "model_id": self.model_id,
            "provider": self.provider,
            "status": self.status,
            "message": self.message,
            "generated_at_utc": self.generated_at_utc,
        }
