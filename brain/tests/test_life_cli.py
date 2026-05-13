"""CLI smoke tests for phase 31 life runtime entrypoint."""

from brain.life import cli


def test_life_cli_status_smoke(capsys):
    status = cli.run(["status"])
    captured = capsys.readouterr().out
    assert status == 0
    assert "nodes=" in captured


def test_life_cli_synth_smoke():
    # Satisfy command parsing and return code path without touching network.
    runtime_status = cli.run(["quality"])
    assert runtime_status == 0
