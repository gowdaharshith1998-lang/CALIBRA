"""Phase 42 neural hook safety defaults."""

from __future__ import annotations

from brain.neural import AttentionHook, GraphAttentionConfig, KVCachedBridge, MemoryTokenConfig
from brain.neural.model_patch_report import generate_patch_report


def test_neural_experiments_disabled_by_default():
    assert not AttentionHook().enabled
    assert not GraphAttentionConfig().enabled
    assert not MemoryTokenConfig().enabled
    assert not KVCachedBridge(enabled=False, dry_run=False).enabled


def test_disabled_hooks_return_blocked_reason():
    report = generate_patch_report("attention", ("test"), enabled=False, dry_run=True)
    assert report.blocked == ("experiment disabled",)


def test_dry_run_false_blocks_direct_patch():
    report = generate_patch_report("attention", ("test",), enabled=True, dry_run=False)
    assert report.blocked == ("direct model patch prohibited by default",)
