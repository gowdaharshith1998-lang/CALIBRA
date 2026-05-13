"""System requirements model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SystemRequirements:
    os_targets: tuple[str, ...] = ("linux", "darwin", "win32")
    python_version: str = ">=3.10"
    gpu_required: bool = False
