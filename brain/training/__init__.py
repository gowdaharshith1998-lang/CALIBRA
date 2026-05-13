"""Adapter training scaffolding with safety-first defaults."""

from .lora_config import LoRAConfig
from .adapter_trainer import AdapterReport, train_adapter
from .adapter_registry import AdapterRecord, AdapterRegistry
from .eval_gate import evaluate_adaptation
from .rollback import rollback

__all__ = [
    "LoRAConfig",
    "AdapterReport",
    "AdapterRecord",
    "train_adapter",
    "AdapterRegistry",
    "evaluate_adaptation",
    "rollback",
]
