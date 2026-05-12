"""Process startup helpers for local API service."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from socket import socket


from .port_manager import pick_port
from .service_config import ServiceConfig
from .vault_paths import RuntimePaths


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _await_open_port(host: str, port: int, *, timeout_s: float = 3.0) -> None:
    end = time.time() + timeout_s
    while time.time() < end:
        sock = socket()
        try:
            sock.settimeout(0.2)
            sock.connect((host, port))
            return
        except OSError:
            pass
        finally:
            sock.close()
        time.sleep(0.1)
    raise RuntimeError(f"service did not start listening on {host}:{port} in time")


def _cleanup_stale_state(paths: RuntimePaths) -> bool:
    if not paths.pid_file.exists():
        return False
    try:
        pid = int(paths.pid_file.read_text(encoding="utf-8").strip())
    except ValueError:
        for target in (paths.pid_file, paths.port_file, paths.meta_file):
            target.unlink(missing_ok=True)
        return True

    if pid <= 0 or not _pid_is_alive(pid):
        for target in (paths.pid_file, paths.port_file, paths.meta_file):
            target.unlink(missing_ok=True)
        return True
    return False


def start_runtime_api(
    config: ServiceConfig,
    paths: RuntimePaths,
    *,
    dry_run: bool = False,
) -> dict:
    if not dry_run:
        _cleanup_stale_state(paths)
    port = pick_port(config.preferred_port, host=config.host)

    if dry_run:
        payload = {
            "status": "simulated",
            "pid": -1,
            "host": config.host,
            "port": port,
            "command": [
                sys.executable,
                "-m",
                "brain.local_api.server",
                "--host",
                config.host,
                "--port",
                str(port),
            ],
        }
        paths.port_file.write_text(str(port), encoding="utf-8")
        paths.pid_file.write_text("-1", encoding="utf-8")
        paths.meta_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return payload

    command = [
        sys.executable,
        "-m",
        "brain.local_api.server",
        "--host",
        config.host,
        "--port",
        str(port),
    ]
    if config.model_cache_path:
        command.extend(["--model-cache-path", str(Path(config.model_cache_path))])
    if not config.local_only:
        command.append("--public")

    with paths.log_file.open("a", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log, env=os.environ.copy())

    payload = {
        "status": "running",
        "pid": proc.pid,
        "host": config.host,
        "port": port,
        "command": command,
    }
    paths.port_file.write_text(str(port), encoding="utf-8")
    paths.pid_file.write_text(str(proc.pid), encoding="utf-8")
    paths.meta_file.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    deadline = time.time() + 3
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"service exited before becoming ready with code {proc.returncode}")
        time.sleep(0.05)
    try:
        _await_open_port(config.host, port)
    except RuntimeError as exc:
        payload["ready_error"] = str(exc)
    return payload


def stop_runtime_api(paths: RuntimePaths) -> bool:
    if not paths.pid_file.exists():
        return False

    pid_text = paths.pid_file.read_text(encoding="utf-8").strip()
    try:
        pid = int(pid_text)
    except ValueError:
        paths.pid_file.unlink(missing_ok=True)
        return False
    if pid <= 0:
        for target in (paths.pid_file, paths.port_file, paths.meta_file):
            target.unlink(missing_ok=True)
        return True

    stopped = True
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(30):
            if not _pid_is_alive(pid):
                break
            time.sleep(0.1)
        else:
            os.kill(pid, signal.SIGKILL)
            for _ in range(20):
                if not _pid_is_alive(pid):
                    break
                time.sleep(0.1)
            else:
                stopped = False
    except ProcessLookupError:
        stopped = False
    else:
        if _pid_is_alive(pid):
            stopped = False
    finally:
        for target in (paths.pid_file, paths.port_file, paths.meta_file):
            target.unlink(missing_ok=True)
    return stopped
