"""Registry for organs."""

from __future__ import annotations

from .base import NeuralOrgan
from .smollm2_organ import SmolLM2Organ


class OrganRegistry:
    """Simple in-memory organ registry."""

    def __init__(self) -> None:
        self._organs: dict[str, NeuralOrgan] = {}

    def register(self, organ: NeuralOrgan) -> None:
        self._organs[organ.name] = organ

    def get(self, name: str) -> NeuralOrgan:
        try:
            return self._organs[name]
        except KeyError as exc:
            raise KeyError(f"organ not found: {name}") from exc

    def list(self) -> list[NeuralOrgan]:
        return list(self._organs.values())

    def default(self) -> NeuralOrgan:
        if "smollm2" in self._organs:
            return self._organs["smollm2"]
        if not self._organs:
            raise KeyError("no organs registered")
        first_name = sorted(self._organs)[0]
        return self._organs[first_name]


def build_default_registry(*, include_local: bool = True) -> OrganRegistry:
    registry = OrganRegistry()
    if include_local:
        registry.register(SmolLM2Organ())
    return registry
