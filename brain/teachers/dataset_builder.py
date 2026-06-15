"""Build dataset examples from consensus and replay outputs."""

from __future__ import annotations

from brain.replay.training_candidate import TrainingCandidate

from .consensus import compute_consensus
from .dataset_example import DatasetExample
from .filters import (
    reject_if_contains_poison,
    reject_if_low_confidence,
    reject_if_not_json_when_required,
)
from .teacher_response import TeacherResponse
from .teacher_task import TeacherTask


class DatasetBuilder:
    def build_from_consensus(
        self,
        task: TeacherTask,
        responses: list[TeacherResponse],
    ) -> DatasetExample | None:
        consensus = compute_consensus(responses)
        if not consensus.agreed:
            return None
        if consensus.selected_response_id is None:
            return None

        selected: TeacherResponse = next(
            response for response in responses if response.id == consensus.selected_response_id
        )
        example = DatasetExample(
            id=f"ds-{task.id}",
            example_type=task.task_type,
            input_text=task.input_text,
            target_text=selected.output_text,
            source_task_id=task.id,
            source_response_ids=tuple(response.id for response in responses),
            quality_score=consensus.confidence,
            metadata={
                "task_type": task.task_type,
                "task_instructions": task.instructions,
                "expected_format": task.expected_format,
                "consensus_reasons": consensus.disagreement_reasons,
            },
        )
        if reject_if_low_confidence(example, threshold=0.6):
            return None
        if reject_if_contains_poison(example.target_text):
            return None
        if reject_if_not_json_when_required(example):
            return None
        return example

    def build_from_training_candidate(self, candidate: TrainingCandidate) -> DatasetExample:
        example = DatasetExample(
            id=f"ds-{candidate.id}",
            example_type=candidate.candidate_type,
            input_text=candidate.input_text,
            target_text=candidate.target_text,
            source_task_id="training_candidate",
            source_response_ids=(),
            quality_score=candidate.confidence,
            metadata={
                "source_candidate_id": candidate.id,
                "source_event_ids": candidate.source_event_ids,
                "source_node_ids": candidate.source_node_ids,
            },
        )
        return example
