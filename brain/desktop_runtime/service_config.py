"""Configuration for the desktop runtime service wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ServiceConfig:
    host: str = "127.0.0.1"
    preferred_port: int = 8765
    runtime_root: Path | str = Path.home() / ".calibra" / "desktop_runtime"
    local_only: bool = True
    model_cache_path: str | None = None
    dry_run: bool = False

    @property
    def runtime_root_path(self) -> Path:
        path = Path(self.runtime_root)
        path.mkdir(parents=True, exist_ok=True)
        return path

