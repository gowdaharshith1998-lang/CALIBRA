"""Export generated examples to JSONL."""

from __future__ import annotations

from pathlib import Path

from .trusted_memory_selector import TrustedTrainingExample


def export_jsonl(examples: tuple[TrustedTrainingExample, ...], path: str) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for example in examples:
            payload = {
                "id": example.id,
                "instruction": example.instruction,
                "input": example.input,
                "output": example.output,
                "facts": list(example.facts),
                "tags": list(example.tags),
            }
            import json

            handle.write(json.dumps(payload) + "\n")
            count += 1
    return count
