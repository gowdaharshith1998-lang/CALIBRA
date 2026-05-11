"""In-memory local model registry and model selection helpers."""

from __future__ import annotations

from importlib.util import find_spec

from .healthcheck import model_health_snapshot
from .model_profile import ModelProfile


def _smollm2_is_available() -> bool:
    if find_spec("transformers") is not None:
        return True
    return False


class LocalModelManager:
    def __init__(self) -> None:
        self._models: dict[str, ModelProfile] = {}
        self._active_id: str | None = None
        self._register_defaults()

    def _register_defaults(self) -> None:
        smollm2 = ModelProfile(
            id="smollm2",
            name="SmolLM2",
            provider="huggingface",
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            path="",
            size_label="small",
            capabilities=("chat", "generate", "extract", "summarize", "route"),
            status="available" if _smollm2_is_available() else "unavailable",
            metadata={"default": True},
        )
        self.register_model(smollm2)
        if smollm2.status == "available":
            self.set_active(smollm2.id)

    def register_model(self, profile: ModelProfile) -> ModelProfile:
        """Register or replace a model profile and return it."""

        if not isinstance(profile, ModelProfile):
            raise TypeError("profile must be a ModelProfile")
        self._models[profile.id] = profile
        return profile

    def list_models(self) -> tuple[ModelProfile, ...]:
        return tuple(self._models[id_] for id_ in sorted(self._models.keys()))

    def set_active(self, model_id: str) -> ModelProfile:
        if model_id not in self._models:
            raise KeyError(f"unknown model id: {model_id!r}")

        # Existing active model is downgraded to available if it was active.
        if self._active_id and self._active_id in self._models:
            active = self._models[self._active_id]
            if active.status == "active":
                active.status = "available"

        model = self._models[model_id]
        model.status = "active"
        self._active_id = model_id
        return model

    def get_active(self) -> ModelProfile | None:
        if self._active_id is None:
            return None
        return self._models.get(self._active_id)

    def healthcheck(self) -> dict:
        return {
            "active_model_id": self._active_id,
            "models": tuple(model_health_snapshot(profile) for profile in self.list_models()),
            "safe": all(profile.status != "error" for profile in self._models.values()),
        }

    def get(self, model_id: str) -> ModelProfile:
        return self._models[model_id]

    def clear(self) -> None:
        self._models = {}
        self._active_id = None


__all__ = ["LocalModelManager"]
