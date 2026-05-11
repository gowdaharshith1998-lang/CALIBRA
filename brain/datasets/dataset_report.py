"""Summary helpers for exported datasets."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha1

from .calibra_example import CalibraDatasetExample
from .dataset_manifest import DatasetManifest


def summarize_dataset(examples: list[CalibraDatasetExample]) -> DatasetManifest:
    digest = sha1()
    for example in examples:
        digest.update(example.id.encode("utf-8"))
        digest.update(example.example_type.encode("utf-8"))

    qualities = [example.quality_score for example in examples]
    return DatasetManifest(
        id=f"dataset-{digest.hexdigest()[:12]}",
        created_at=datetime.now(timezone.utc),
        example_count=len(examples),
        types=dict(Counter(example.example_type for example in examples)),
        min_quality=min(qualities) if qualities else 0.0,
        max_quality=max(qualities) if qualities else 0.0,
    )


__all__ = ["summarize_dataset"]
