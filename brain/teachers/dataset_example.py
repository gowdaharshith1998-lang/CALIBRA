"""Dataset rows prepared by replay/council planning."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DatasetExample:
    id: str
    example_type: str
    input_text: str
    target_text: str
    source_task_id: str
    source_response_ids: tuple[str, ...]
    quality_score: float
    metadata: dict = field(default_factory=dict)
