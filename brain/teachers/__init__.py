"""Teacher council abstractions for future benchmarked distillation."""

from .consensus import ConsensusResult, compute_consensus
from .dataset_builder import DatasetBuilder
from .dataset_example import DatasetExample
from .filters import (
    reject_if_contains_poison,
    reject_if_low_confidence,
    reject_if_not_json_when_required,
)
from .teacher import TeacherModel
from .teacher_council import TeacherCouncil
from .teacher_response import TeacherResponse
from .teacher_task import TeacherTask

__all__ = [
    "ConsensusResult",
    "DatasetBuilder",
    "DatasetExample",
    "TeacherCouncil",
    "TeacherModel",
    "TeacherResponse",
    "TeacherTask",
    "compute_consensus",
    "reject_if_contains_poison",
    "reject_if_low_confidence",
    "reject_if_not_json_when_required",
]
