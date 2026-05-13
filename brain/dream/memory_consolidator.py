"""Consolidate weak or duplicate memories."""

from __future__ import annotations


def consolidate(node_ids: tuple[str, ...], *, dry_run: bool = True) -> tuple[str, ...]:
    # Deterministic policy: no deletes by default.
    return node_ids
