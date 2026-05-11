"""Model manager summary helpers."""

from __future__ import annotations

from datetime import datetime, timezone

from brain.models import LocalModelManager


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_model_summary(model_manager: LocalModelManager | None = None) -> dict:
    manager = model_manager or LocalModelManager()
    models = sorted(
        (
            {
                "id": model.id,
                "name": model.name,
                "provider": model.provider,
                "model_id": model.model_id,
                "status": model.status,
                "capabilities": model.capabilities,
            }
            for model in manager.list_models()
        ),
        key=lambda model: model["id"],
    )
    return {
        "summary_generated_utc": _now_utc(),
        "active_model_id": manager.get_active().id if manager.get_active() else None,
        "models": models,
        "count": len(models),
    }


__all__ = ["build_model_summary"]
