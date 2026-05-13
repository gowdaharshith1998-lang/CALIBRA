"""LoRA configuration value type."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoRAConfig:
    base_model_id: str
    adapter_name: str
    r: int
    alpha: int
    dropout: float
    target_modules: tuple[str, ...]
    max_steps: int
    learning_rate: float
    dataset_path: str
    output_dir: str
    dry_run: bool = True
