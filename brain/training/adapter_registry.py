"""Track adapters and training metadata."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from .lora_config import LoRAConfig


@dataclass(frozen=True)
class AdapterRecord:
    adapter_id: str
    base_model_id: str
    dataset_hash: str
    skill_ids: tuple[str, ...]
    config: LoRAConfig
    eval_score_before: float
    eval_score_after: float
    accepted: bool
    created_at: datetime


class AdapterRegistry:
    def __init__(self, records: dict[str, AdapterRecord] | None = None) -> None:
        self.records: dict[str, AdapterRecord] = dict(records or {})

    def register(self, record: AdapterRecord) -> None:
        self.records[record.adapter_id] = record

    def get(self, adapter_id: str) -> AdapterRecord | None:
        return self.records.get(adapter_id)

    def list_all(self) -> tuple[AdapterRecord, ...]:
        return tuple(sorted(self.records.values(), key=lambda item: item.created_at))
