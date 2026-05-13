"""Controlled raw-parameter experiment sandbox."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RawParamExperiment:
    id: str
    base_model_id: str
    dataset_id: str
    trainable_parameter_groups: tuple[str, ...]
    frozen_parameter_groups: tuple[str, ...]
    max_train_steps: int
    max_delta_norm: float
    dry_run: bool = True
    allow_raw_parameter_update: bool = False
    checkpoint_before: bool = True
    eval_before_after: bool = True
    rollback_on_regression: bool = True


@dataclass(frozen=True)
class RawParamResult:
    allowed: bool
    message: str


def run_raw_param_experiment(experiment: RawParamExperiment) -> RawParamResult:
    if not experiment.allow_raw_parameter_update:
        return RawParamResult(False, "raw parameter updates are disabled")

    if experiment.max_train_steps > 1000:
        return RawParamResult(False, "max_train_steps exceeds safe limit")
    if experiment.max_delta_norm <= 0:
        return RawParamResult(False, "max_delta_norm must be positive")
    if experiment.max_delta_norm > 0.5:
        return RawParamResult(False, "delta norm too high")
    if not experiment.checkpoint_before:
        return RawParamResult(False, "checkpoint_before must be enabled")
    if not experiment.eval_before_after:
        return RawParamResult(False, "eval_before_after must be enabled")

    if experiment.dry_run:
        return RawParamResult(True, "raw-parameter dry run completed")
    if not experiment.rollback_on_regression:
        return RawParamResult(False, "rollback_on_regression required for non-dry-run")
    return RawParamResult(True, "experiment simulated with rollback safeguards")
