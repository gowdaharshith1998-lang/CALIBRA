"""Simulated adapter trainer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import md5

from .lora_config import LoRAConfig


@dataclass(frozen=True)
class AdapterReport:
    adapter_name: str
    adapter_id: str
    dry_run: bool
    accepted: bool
    message: str
    generated_at: datetime
    dataset_hash: str


def _normalize_path(path: str) -> str:
    return path.strip().lower()


def train_adapter(config: LoRAConfig) -> AdapterReport:
    if config.dry_run:
        message = "dry run complete"
    else:
        message = "training would update adapter weights"

    if config.r <= 0 or config.alpha <= 0:
        return AdapterReport(
            adapter_name=config.adapter_name,
            adapter_id=f"adapter-{md5(_normalize_path(config.adapter_name).encode('utf-8')).hexdigest()[:12]}",
            dry_run=config.dry_run,
            accepted=False,
            message="invalid LoRA dimensions",
            generated_at=datetime.now(timezone.utc),
            dataset_hash=md5(_normalize_path(config.dataset_path).encode("utf-8")).hexdigest(),
        )

    if config.max_steps > 5000:
        return AdapterReport(
            adapter_name=config.adapter_name,
            adapter_id=f"adapter-{md5(_normalize_path(config.adapter_name).encode('utf-8')).hexdigest()[:12]}",
            dry_run=config.dry_run,
            accepted=False,
            message="max_steps too high",
            generated_at=datetime.now(timezone.utc),
            dataset_hash=md5(_normalize_path(config.dataset_path).encode("utf-8")).hexdigest(),
        )

    if not config.dataset_path:
        return AdapterReport(
            adapter_name=config.adapter_name,
            adapter_id=f"adapter-{md5(_normalize_path(config.adapter_name).encode('utf-8')).hexdigest()[:12]}",
            dry_run=config.dry_run,
            accepted=False,
            message="dataset_path is required",
            generated_at=datetime.now(timezone.utc),
            dataset_hash=md5(_normalize_path(config.dataset_path).encode("utf-8")).hexdigest(),
        )

    return AdapterReport(
        adapter_name=config.adapter_name,
        adapter_id=f"adapter-{md5(_normalize_path(config.adapter_name).encode('utf-8')).hexdigest()[:12]}",
        dry_run=config.dry_run,
        accepted=True,
        message=message,
        generated_at=datetime.now(timezone.utc),
        dataset_hash=md5(_normalize_path(config.dataset_path).encode("utf-8")).hexdigest(),
    )
