"""Tests for the canonical Calibra command-line entry point."""

from __future__ import annotations

from argparse import Namespace

from brain import cli


def test_parse_args_defaults_to_desktop_runtime_contract() -> None:
    args = cli.parse_args([])

    assert args.host == "127.0.0.1"
    assert args.port == 7000
    assert args.no_browser is False
    assert args.log_level == "info"


def test_main_picks_next_free_port_and_runs_server(monkeypatch) -> None:
    calls: dict[str, object] = {}

    monkeypatch.setattr(cli, "pick_port", lambda preferred, host: 7001)
    monkeypatch.setattr(cli, "schedule_browser_open", lambda *_args, **_kwargs: calls.setdefault("browser", True))

    def _fake_run_server(args: Namespace, port: int) -> int:
        calls["args"] = args
        calls["port"] = port
        return 0

    monkeypatch.setattr(cli, "run_server", _fake_run_server)

    exit_code = cli.main(["--port", "7000"])

    assert exit_code == 0
    assert calls["port"] == 7001
    assert calls["browser"] is True


def test_main_honors_no_browser(monkeypatch) -> None:
    calls: dict[str, object] = {}

    monkeypatch.setattr(cli, "pick_port", lambda preferred, host: preferred)
    monkeypatch.setattr(cli, "schedule_browser_open", lambda *_args, **_kwargs: calls.setdefault("browser", True))
    monkeypatch.setattr(cli, "run_server", lambda _args, _port: 0)

    assert cli.main(["--no-browser"]) == 0
    assert "browser" not in calls


def test_hidden_chat_mode_uses_absorbed_legacy_loop(monkeypatch) -> None:
    calls: dict[str, object] = {}

    def _fake_chat_loop() -> int:
        calls["chat"] = True
        return 0

    monkeypatch.setattr(cli, "run_chat_loop", _fake_chat_loop)

    assert cli.main(["--chat"]) == 0
    assert calls["chat"] is True
