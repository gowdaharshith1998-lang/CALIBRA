"""Tests for Phase 49 desktop supervisor helpers."""

from __future__ import annotations

from pathlib import Path

from brain.desktop_runtime import ServiceConfig, status, stop, serve
from brain.desktop_runtime import startup


def test_status_reports_stopped_when_no_state(tmp_path: Path) -> None:
    cfg = ServiceConfig(runtime_root=tmp_path / "runtime", preferred_port=9001)
    report = status(config=cfg)
    assert report["status"] == "stopped"
    assert report["running"] is False


def test_serve_dry_run_writes_state(tmp_path: Path) -> None:
    cfg = ServiceConfig(runtime_root=tmp_path / "runtime", preferred_port=9002, dry_run=True)
    report = serve(config=cfg, dry_run=True)
    assert report["status"] == "simulated"
    assert report["pid"] == -1
    assert cfg.runtime_root_path.joinpath("calibra.port").exists()
    assert cfg.runtime_root_path.joinpath("calibra.pid").exists()
    assert cfg.runtime_root_path.joinpath("calibra.runtime.json").exists()


def test_serve_and_status_with_mocked_process(tmp_path: Path, monkeypatch) -> None:
    calls: list[list[str]] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 55555

        def poll(self) -> None:
            return None

    def _fake_popen(cmd, *args, **kwargs):
        calls.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(startup.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(startup, "pick_port", lambda *_args, **_kwargs: 9003)
    monkeypatch.setattr("brain.desktop_runtime.supervisor._pid_is_alive", lambda _pid: True)

    cfg = ServiceConfig(runtime_root=tmp_path / "runtime", preferred_port=9003)
    report = serve(config=cfg, dry_run=False)
    assert report["status"] == "running"
    assert report["pid"] == 55555
    assert calls

    current = status(config=cfg)
    assert current["status"] == "running"
    assert current["running"] is True


def test_status_detects_stale_pid_and_reports_stopped(tmp_path: Path, monkeypatch) -> None:
    cfg = ServiceConfig(runtime_root=tmp_path / "runtime", preferred_port=9005)

    pid_file = cfg.runtime_root_path.joinpath("calibra.pid")
    cfg.runtime_root_path.mkdir(parents=True, exist_ok=True)
    pid_file.write_text("99999", encoding="utf-8")
    cfg.runtime_root_path.joinpath("calibra.port").write_text("9005", encoding="utf-8")

    def _always_alive(pid: int) -> bool:
        return False

    monkeypatch.setattr("brain.desktop_runtime.supervisor._pid_is_alive", _always_alive)
    current = status(config=cfg)
    assert current["status"] == "stopped"
    assert current["running"] is False


def test_stop_kills_process_and_clears_state(tmp_path: Path, monkeypatch) -> None:
    calls: list[int] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.pid = 12345

        def poll(self) -> None:
            return None

    monkeypatch.setattr(startup.subprocess, "Popen", lambda *_args, **_kwargs: _FakeProc())
    monkeypatch.setattr(startup, "pick_port", lambda *_args, **_kwargs: 9004)
    monkeypatch.setattr(startup, "_pid_is_alive", lambda _pid: False)
    monkeypatch.setattr(startup.os, "kill", lambda pid, sig: calls.append(pid))

    cfg = ServiceConfig(runtime_root=tmp_path / "runtime", preferred_port=9004)
    serve(config=cfg, dry_run=False)
    stopped = stop(config=cfg)

    assert stopped is True
    assert calls == [12345]
    assert not cfg.runtime_root_path.joinpath("calibra.pid").exists()
    assert not cfg.runtime_root_path.joinpath("calibra.port").exists()
    assert not cfg.runtime_root_path.joinpath("calibra.runtime.json").exists()
