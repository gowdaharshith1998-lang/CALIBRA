"""Atomic JSONL dataset export and import."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .calibra_example import CalibraDatasetExample
from .dataset_manifest import DatasetManifest
from .dataset_report import summarize_dataset


def _to_record(example: CalibraDatasetExample) -> dict:
    record = asdict(example)
    record["created_at"] = example.created_at.isoformat()
    return record


def _from_record(record: dict) -> CalibraDatasetExample:
    return CalibraDatasetExample(
        id=record["id"],
        example_type=record["example_type"],
        input_text=record["input_text"],
        target_text=record["target_text"],
        quality_score=float(record["quality_score"]),
        source_ids=tuple(record.get("source_ids", ())),
        created_at=datetime.fromisoformat(record["created_at"]),
        metadata=dict(record.get("metadata", {})),
    )


class JsonlDatasetExporter:
    def export(
        self, examples: list[CalibraDatasetExample], path: Path | str
    ) -> DatasetManifest:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.tmp")

        with tmp_path.open("w", encoding="utf-8") as handle:
            for example in examples:
                handle.write(json.dumps(_to_record(example), sort_keys=True))
                handle.write("\n")

        os.replace(tmp_path, target)
        return summarize_dataset(examples)

    def load(self, path: Path | str) -> list[CalibraDatasetExample]:
        target = Path(path)
        examples: list[CalibraDatasetExample] = []
        with target.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                examples.append(_from_record(json.loads(line)))
        return examples


__all__ = ["JsonlDatasetExporter"]
