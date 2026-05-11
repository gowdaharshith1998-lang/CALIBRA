"""Quality and poison filters for dataset examples."""

from __future__ import annotations

from brain.graph_memory import GraphNode
from brain.immune.poison_guard import evaluate_poison_text

from .calibra_example import CalibraDatasetExample


def keep_high_quality(
    example: CalibraDatasetExample, *, threshold: float = 0.65
) -> bool:
    return example.quality_score >= threshold


def reject_poisoned_example(example: CalibraDatasetExample) -> bool:
    text = f"{example.input_text}\n{example.target_text}"
    node = GraphNode(
        id=f"dataset-{example.id}",
        node_type="belief",
        text=text,
        confidence=example.quality_score,
        trust=example.quality_score,
    )
    profile = evaluate_poison_text(node)
    return profile.state == "quarantined"


def reject_empty_or_too_short(
    example: CalibraDatasetExample, *, min_chars: int = 5
) -> bool:
    return (
        len(example.input_text.strip()) < min_chars
        or len(example.target_text.strip()) < min_chars
    )


__all__ = [
    "keep_high_quality",
    "reject_empty_or_too_short",
    "reject_poisoned_example",
]
