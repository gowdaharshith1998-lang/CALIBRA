"""Safety checks for raw param experiments."""

from __future__ import annotations


def validate_config(
    max_train_steps: int,
    max_delta_norm: float,
    *,
    allow_raw_parameter_update: bool,
    checkpoint_before: bool,
    eval_before_after: bool,
    rollback_on_regression: bool,
) -> tuple[bool, str]:
    if not allow_raw_parameter_update:
        return False, "disabled by default"
    if max_train_steps <= 0:
        return False, "max_train_steps must be positive"
    if max_train_steps > 1000:
        return False, "max_train_steps exceeds configured safe limit"
    if max_delta_norm <= 0:
        return False, "max_delta_norm must be positive"
    if max_delta_norm > 0.5:
        return False, "delta too large"
    if not checkpoint_before:
        return False, "checkpoint_before required"
    if not eval_before_after:
        return False, "eval_before_after required"
    if not rollback_on_regression:
        return False, "rollback required on regression"
    return True, "ok"
