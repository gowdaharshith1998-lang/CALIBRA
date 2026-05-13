"""Phase 46 installable app manifest checks."""

from __future__ import annotations

from brain.app_manifest import AppReadinessReport, assess_readiness, build_default_manifest


def test_manifest_build_has_safe_defaults():
    manifest = build_default_manifest()
    assert manifest.name == "calibra-backend"
    assert manifest.training_disabled
    assert manifest.raw_parameter_disabled
    assert "no_ui" in manifest.safe_mode_flags


def test_app_readiness_default_is_blocker_free():
    report = assess_readiness()
    assert isinstance(report, AppReadinessReport)
    assert report.backend_ok and report.local_model_ok and report.graph_memory_ok
    assert report.training_safe_mode
    assert report.raw_param_disabled
    assert report.blockers == ()
