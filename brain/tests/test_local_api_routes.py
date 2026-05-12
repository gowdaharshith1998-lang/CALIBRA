"""Route-level coverage for local API endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from brain.local_api.server import build_app
from brain.local_api.state import LocalApiRuntime
from brain.model_hub import LocalModelManifest


def _build_client(tmp_path: Path) -> tuple[LocalApiRuntime, TestClient]:
    runtime = LocalApiRuntime.build(root=tmp_path / "runtime", model_cache_path=tmp_path / "cache")
    app = build_app(runtime=runtime, local_only=False)
    return runtime, TestClient(app)


def test_models_endpoints(tmp_path: Path, monkeypatch) -> None:
    runtime, client = _build_client(tmp_path)

    models = client.get("/models")
    assert models.status_code == 200
    model_payload = models.json()
    assert "models" in model_payload
    assert "active_model_id" in model_payload

    pulled = LocalModelManifest(
        id="custom",
        name="custom model",
        provider="hf",
        source="hf",
        model_id="custom",
        local_path="/tmp/custom",
        quantization=None,
        size_label="small",
        capabilities=("chat",),
        status="downloaded",
        downloaded_at=None,
        active=False,
        metadata={},
    )
    monkeypatch.setattr(runtime.model_hub, "pull", lambda *_, **__: pulled)
    pull_resp = client.post("/models/pull", json={"model_id": "hf:custom", "dry_run": True})
    assert pull_resp.status_code == 200
    assert pull_resp.json()["id"] == "custom"

    monkeypatch.setattr(runtime.model_hub, "activate", lambda *_, **__: pulled)
    activate_resp = client.post("/models/activate", json={"model_id": "custom"})
    assert activate_resp.status_code == 200
    assert activate_resp.json()["id"] == "custom"

    unload_resp = client.post("/models/unload")
    assert unload_resp.status_code == 200
    assert unload_resp.json()["status"] == "ok"


def test_memory_endpoints(tmp_path: Path) -> None:
    _, client = _build_client(tmp_path)

    summary = client.get("/memory/summary")
    assert summary.status_code == 200
    assert "graph" in summary.json()

    remember = client.post("/memory/remember", json={"text": "Test memory sentence."})
    assert remember.status_code == 200
    assert remember.json()["document_id"]


def test_skills_install_and_list(tmp_path: Path) -> None:
    _, client = _build_client(tmp_path)

    install = client.post(
        "/skills/install",
        json={"name": "Demo Skill", "markdown": "# Demo", "triggers": ["evidence", "facts"]},
    )
    assert install.status_code == 200
    payload = install.json()
    assert payload["status"] == "installed"
    assert payload["skill"]["name"] == "Demo Skill"

    skills = client.get("/skills")
    assert skills.status_code == 200
    assert any(item["id"] == payload["skill"]["id"] for item in skills.json()["skills"])


def test_automation_routes(tmp_path: Path, monkeypatch) -> None:
    runtime, client = _build_client(tmp_path)

    class _Report:
        actions_taken = ("tool:auto_ok",)
        unsafe_actions_blocked = ("tool:unsafe",)
        weights_mutated = False

    monkeypatch.setattr(runtime.life_runtime, "auto", lambda goal: _Report())

    run_resp = client.post("/automation/run", json={"goal": "test automation goal"})
    assert run_resp.status_code == 200
    assert run_resp.json()["status"] == "done"

    jobs = client.get("/automation/jobs")
    assert jobs.status_code == 200
    assert len(jobs.json()["jobs"]) == 1
    assert jobs.json()["jobs"][0]["goal"] == "test automation goal"


def test_learning_routes(tmp_path: Path) -> None:
    _, client = _build_client(tmp_path)

    status = client.get("/learning/status")
    assert status.status_code == 200
    assert status.json()["training_enabled"] is False

    export = client.post("/learning/export-dataset", json={"dry_run": True})
    assert export.status_code == 200
    assert export.json()["accepted"] is True

    dry_run = client.post(
        "/learning/adapter-dry-run",
        json={"adapter_name": "local", "allow_raw_parameter_update": True},
    )
    assert dry_run.status_code == 200
    assert dry_run.json()["accepted"] is False

    evals = client.get("/learning/evals")
    assert evals.status_code == 200
    assert "raw_parameter_updates" in evals.json()


def test_security_routes_are_available(tmp_path: Path) -> None:
    _, client = _build_client(tmp_path)

    status = client.get("/security/status")
    assert status.status_code == 200
    assert status.json()["local_only"] in {True, False}

    scan = client.post("/security/scan", json={"target": __file__})
    assert scan.status_code == 200
    payload = scan.json()
    assert "file" in payload
    assert payload["file"] == str(Path(__file__))


def test_chat_and_synth_and_settings_routes(tmp_path: Path) -> None:
    _, client = _build_client(tmp_path)

    chat = client.post("/chat", json={"message": "What can you do?", "mode": "graph"})
    assert chat.status_code == 200
    assert chat.json()["mode"] == "graph"

    synth = client.post("/synth", json={"message": "Summarize local graph"})
    assert synth.status_code == 200
    assert synth.json()["mode"] == "synth"

    settings = client.get("/settings")
    assert settings.status_code == 200
    assert "settings" in settings.json()

    updated = client.post(
        "/settings",
        json={
            "local_api_port": 8877,
            "safe_mode": False,
            "training_enabled": True,
            "raw_param_enabled": True,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["status"] == "ok"
