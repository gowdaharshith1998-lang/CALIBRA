"""Launch contract defaults for backend process."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LaunchContract:
    host: str = "127.0.0.1"
    port: int = 0
    enable_local_api: bool = True
    timeout_seconds: int = 30
