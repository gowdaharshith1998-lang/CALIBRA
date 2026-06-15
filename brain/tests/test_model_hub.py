"""Tests for Phase 47 model hub behavior."""

from __future__ import annotations

from pathlib import Path

from brain.model_hub import ModelHub
from brain.model_hub.model_manifest import LocalModelManifest


def test_catalog_lists_seed_models(tmp_path: Path) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    ids = {item.id for item in hub.catalog()}
    assert ids >= {
        "smollm2",
        "qwen2.5-1.5b-instruct",
        "qwen2.5-3b-instruct",
        "phi-3.5-mini-instruct",
        "gemma-2-2b-it",
        "ollama-qwen2.5",
        "ollama-llama3.2",
        "ollama-mistral",
        "gguf-local-file",
    }


def test_pull_dry_run_persists_manifest(tmp_path: Path) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    result = hub.pull("smollm2", dry_run=True)
    assert result.id == "smollm2"
    assert result.status == "downloaded"
    assert result.local_path is not None
    assert hub.get("smollm2") == result


def test_hf_provider_can_be_mocked(tmp_path: Path, monkeypatch) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    calls: list[str] = []

    class _MockProvider:
        name = "hf"

        def pull(
            self, model_id: str, *, manifest: LocalModelManifest, **_: object
        ) -> LocalModelManifest:
            calls.append(model_id)
            return manifest.set_downloaded("/tmp/mock.hf")

    monkeypatch.setattr("brain.model_hub.model_downloader.get_provider", lambda _: _MockProvider())

    result = hub.pull("hf:mocked/hf", provider_hint="hf")
    assert result.provider == "hf"
    assert result.local_path == "/tmp/mock.hf"
    assert calls == ["mocked/hf"]


def test_ollama_provider_can_be_mocked(tmp_path: Path, monkeypatch) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    calls: list[str] = []

    class _MockProvider:
        name = "ollama"

        def pull(
            self, model_id: str, *, manifest: LocalModelManifest, **_: object
        ) -> LocalModelManifest:
            calls.append(model_id)
            return manifest.set_downloaded("/tmp/mock.ollama")

    monkeypatch.setattr("brain.model_hub.model_downloader.get_provider", lambda _: _MockProvider())

    result = hub.pull("ollama:test", provider_hint="ollama")
    assert result.provider == "ollama"
    assert result.local_path == "/tmp/mock.ollama"
    assert calls == ["test"]


def test_gguf_file_can_be_registered(tmp_path: Path) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    source = tmp_path / "model.gguf"
    source.write_text("gguf")
    result = hub.add_gguf(source, dry_run=True)
    assert result.provider == "gguf"
    assert result.source == str(source)
    assert result.local_path == str(source.resolve())
    assert hub.get(result.id) == result


def test_activate_marks_model_active(tmp_path: Path) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    manifest = hub.pull("smollm2", dry_run=False)
    assert not manifest.active
    activated = hub.activate("smollm2")
    assert activated.active
    assert any(item.active for item in hub.catalog() if item.id == "smollm2")


def test_activate_unavailable_does_not_crash(tmp_path: Path) -> None:
    hub = ModelHub(cache_root=tmp_path / "cache")
    result = hub.activate("not-present-in-catalog")
    assert result.id == "not-present-in-catalog"
    assert result.status == "unavailable"
    assert not result.active
    assert any(item.id == "not-present-in-catalog" for item in hub.catalog())
