"""Graph attention experiment settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GraphAttentionConfig:
    enabled: bool = False
    dry_run: bool = True
    max_nodes: int = 0

    def validate(self) -> bool:
        return not self.enabled or self.dry_run
