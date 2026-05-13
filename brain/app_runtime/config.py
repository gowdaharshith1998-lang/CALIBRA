"""Runtime config for application layer."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeConfig:
    training_disabled: bool = True
    raw_parameter_disabled: bool = True
    safe_mode: bool = True
    local_api_enabled: bool = False
