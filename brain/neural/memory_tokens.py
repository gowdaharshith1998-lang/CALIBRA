"""Graph memory token injection config."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryTokenConfig:
    enabled: bool = False
    dry_run: bool = True
    tokens_per_fact: int = 0

    def validate(self) -> bool:
        return not self.enabled or self.dry_run
