"""Tests for Phase 29 local model manager."""

from __future__ import annotations

from brain.models import LocalModelManager, ModelProfile


def test_register_and_list_model():
    manager = LocalModelManager()
    profile = ModelProfile(
        id="tiny-local",
        name="Tiny Local",
        provider="local",
        model_id="tiny-local-001",
        path="/tmp/tiny-local",
        size_label="tiny",
        capabilities=("chat",),
        status="unavailable",
    )
    manager.register_model(profile)

    listed = {model.id: model for model in manager.list_models()}
    assert "tiny-local" in listed


def test_set_active_model():
    manager = LocalModelManager()
    profile = ModelProfile(
        id="tiny-local",
        name="Tiny Local",
        provider="local",
        model_id="tiny-local-001",
        path="/tmp/tiny-local",
        size_label="tiny",
        capabilities=("chat",),
        status="available",
    )
    manager.register_model(profile)
    manager.set_active("tiny-local")

    active = manager.get_active()
    assert active is not None
    assert active.id == "tiny-local"
    assert active.status == "active"


def test_smollm2_default_profile_exists():
    manager = LocalModelManager()
    listed = {model.id: model for model in manager.list_models()}
    assert "smollm2" in listed


def test_healthcheck_returns_safe_status():
    manager = LocalModelManager()
    report = manager.healthcheck()
    assert report["safe"] is True or report["safe"] is False
    assert "models" in report
    assert isinstance(report["models"], tuple)


def test_unavailable_model_does_not_crash():
    manager = LocalModelManager()
    manager.register_model(
        ModelProfile(
            id="offline",
            name="Offline Model",
            provider="local",
            model_id="offline-001",
            path="/tmp/offline",
            size_label="tiny",
            capabilities=("chat",),
            status="unavailable",
        )
    )

    # Should be safe to call even for unavailable models.
    report = manager.healthcheck()
    assert any(model["id"] == "offline" for model in report["models"])
