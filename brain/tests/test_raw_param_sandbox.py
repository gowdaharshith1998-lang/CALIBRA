"""Phase 38 raw-parameter sandbox checks."""

from __future__ import annotations

from brain.training.delta_tracker import delta_norm, exceeds_limit
from brain.training.raw_param_lab import RawParamExperiment, run_raw_param_experiment
from brain.training.safety_eval import validate_config


def test_default_raw_experiment_is_blocked():
    result = run_raw_param_experiment(
        RawParamExperiment(
            id="exp-default",
            base_model_id="smollm2",
            dataset_id="ds-1",
            trainable_parameter_groups=("attention",),
            frozen_parameter_groups=("embeddings",),
            max_train_steps=64,
            max_delta_norm=0.1,
        )
    )
    assert not result.allowed
    assert result.message == "raw parameter updates are disabled"


def test_dry_run_with_safe_config_succeeds():
    result = run_raw_param_experiment(
        RawParamExperiment(
            id="exp-safe",
            base_model_id="smollm2",
            dataset_id="ds-1",
            trainable_parameter_groups=("attention",),
            frozen_parameter_groups=("embeddings",),
            max_train_steps=64,
            max_delta_norm=0.1,
            dry_run=True,
            allow_raw_parameter_update=True,
        )
    )
    assert result.allowed
    assert result.message == "raw-parameter dry run completed"


def test_unsafe_delta_raises():
    result = run_raw_param_experiment(
        RawParamExperiment(
            id="exp-unsafe",
            base_model_id="smollm2",
            dataset_id="ds-1",
            trainable_parameter_groups=("attention",),
            frozen_parameter_groups=("embeddings",),
            max_train_steps=2001,
            max_delta_norm=10.0,
            dry_run=True,
            allow_raw_parameter_update=True,
        )
    )
    assert not result.allowed


def test_delta_norm_gate():
    assert delta_norm((3.0, 4.0)) == 5.0
    assert exceeds_limit((3.0, 4.0), 4.9)
    assert not exceeds_limit((3.0, 4.0), 5.1)


def test_validation_requires_explicit_safeguards():
    ok, msg = validate_config(
        max_train_steps=64,
        max_delta_norm=0.1,
        allow_raw_parameter_update=False,
        checkpoint_before=True,
        eval_before_after=True,
        rollback_on_regression=True,
    )
    assert not ok
    assert "disabled by default" in msg
