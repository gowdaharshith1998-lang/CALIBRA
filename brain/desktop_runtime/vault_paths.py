"""Path helpers for desktop runtime supervisor state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    root: Path

    @property
    def pid_file(self) -> Path:
        return self.root / "calibra.pid"

    @property
    def port_file(self) -> Path:
        return self.root / "calibra.port"

    @property
    def meta_file(self) -> Path:
        return self.root / "calibra.runtime.json"

    @property
    def log_file(self) -> Path:
        return self.root / "calibra.log"


def build_paths(root: Path) -> RuntimePaths:
    root.mkdir(parents=True, exist_ok=True)
    return RuntimePaths(root=root)

