"""Rollback helper for adapter activation."""

from __future__ import annotations


def rollback(current_adapter: str | None, candidate_adapter: str | None = None) -> str | None:
    return current_adapter if candidate_adapter is None else candidate_adapter


def require_rollback(target_adapter: str | None) -> bool:
    return target_adapter is not None
