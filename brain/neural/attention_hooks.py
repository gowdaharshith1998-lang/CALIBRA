"""Placeholder for attention hook toggles."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AttentionHook:
    enabled: bool = False
    dry_run: bool = True

    def validate(self) -> bool:
        return not self.enabled or self.dry_run
