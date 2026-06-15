"""Manifest metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .system_requirements import SystemRequirements


@dataclass(frozen=True)
class AppManifest:
    name: str
    backend_version: str
    requirements: SystemRequirements
    data_dir: str
    vault_path: str
    safe_mode_flags: tuple[str, ...]
    training_disabled: bool = True
    raw_parameter_disabled: bool = True


def build_default_manifest(
    *, vault_path: str | None = None, data_dir: str | None = None
) -> AppManifest:
    base = Path.home() / ".calibra" / "app"
    return AppManifest(
        name="calibra-backend",
        backend_version="0.1.0",
        requirements=SystemRequirements(),
        data_dir=str(data_dir or (base / "data")),
        vault_path=str(vault_path or (base / "vault")),
        safe_mode_flags=("no_ui", "raw_params_disabled", "weights_locked"),
    )
