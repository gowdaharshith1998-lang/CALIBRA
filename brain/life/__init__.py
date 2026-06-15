"""Life runtime backend package for phase 31."""

from .cli import main
from .cli import run as cli_run
from .runtime import (
    AnswerResult,
    IngestResult,
    LifeCycleReport,
    LifeRuntime,
    LifeStatus,
    MemoryWriteResult,
    SynthesisResult,
    TeachResult,
)

__all__ = [
    "AnswerResult",
    "IngestResult",
    "LifeCycleReport",
    "LifeRuntime",
    "LifeStatus",
    "MemoryWriteResult",
    "SynthesisResult",
    "TeachResult",
    "cli_run",
    "main",
]
