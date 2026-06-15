"""Policy derivation and gating utilities for memory persistence."""

from __future__ import annotations

from brain.storage import MemoryPolicy

from .sensitivity import SensitivityClassifier


def propose_policy_for_text(text: str, source_type: str) -> MemoryPolicy:
    sensitivity = SensitivityClassifier().classify(text)

    if sensitivity == "secret":
        return MemoryPolicy(storage_mode="local_only", sensitivity="secret", user_approved=True)

    if sensitivity == "low":
        return MemoryPolicy(storage_mode="local_only", sensitivity="low")

    if sensitivity == "high":
        return MemoryPolicy(storage_mode="cloud_sync", sensitivity="high")

    medium_mode = (
        "local_only"
        if source_type in {"local_terminal_log", "manual_note", "terminal_log"}
        else "cloud_sync"
    )
    return MemoryPolicy(storage_mode=medium_mode, sensitivity="medium")


def should_auto_store(policy: MemoryPolicy) -> bool:
    if policy.is_expired():
        return False
    if policy.storage_mode == "never_store":
        return False
    if policy.sensitivity == "secret":
        return False
    if policy.requires_approval():
        return False
    return True
