"""Calibra MCP config — paths, scope rules, extraction settings."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CalibraConfig:
    """Config for the Calibra MCP server.

    Attributes:
        global_dir: directory for the global brain (default ~/.calibra/).
        project_dir: directory for the per-project brain
            (default <cwd>/.calibra/). Can be overridden by the
            MCP_PROJECT_DIR environment variable.
        autosave_observations: save after this many observations.
        autosave_seconds: save at most this often, in seconds.
        regex_min_confidence: drop regex triples below this confidence.
        llm_min_confidence: drop async LLM triples below this confidence.
        load_error_log: where to log load failures.
    """

    global_dir: Path
    project_dir: Path
    autosave_observations: int = 10
    autosave_seconds: float = 60.0
    regex_min_confidence: float = 0.6
    llm_min_confidence: float = 0.6
    load_error_log: Path = Path.home() / ".calibra" / "load_errors.log"

    @property
    def global_brain_path(self) -> Path:
        return self.global_dir / "global.db"

    @property
    def project_brain_path(self) -> Path:
        return self.project_dir / "project.db"

    @property
    def queue_path(self) -> Path:
        return self.global_dir / "queue.jsonl"


def max_drain_concurrency(*, default: int = 1) -> int:
    """Bounded parallelism for BackgroundDrainer extraction subprocesses.

    Phase 5.9: prefer ``CALIBRA_MAX_DRAIN_CONCURRENCY``; fall back to the
    legacy ``CALIBRA_DRAIN_MAX_CONCURRENT``. Default ``1`` keeps RAM-safe
    on 14GB hosts; LoCoMo / throughput workloads set a higher value.
    """
    v = os.environ.get("CALIBRA_MAX_DRAIN_CONCURRENCY")
    if v is None:
        v = os.environ.get("CALIBRA_DRAIN_MAX_CONCURRENT")
    if v is None:
        return default
    try:
        return max(1, int(v))
    except ValueError:
        return default


def _writable_dir(path: Path) -> Path:
    """Return a writable directory, or raise OSError when this is impossible."""
    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".calibra_write_probe"
    try:
        with open(probe, "a", encoding="utf-8"):
            pass
    finally:
        try:
            probe.unlink()
        except FileNotFoundError:
            pass
    return path


def default_config() -> CalibraConfig:
    """Build a CalibraConfig from env vars + sensible defaults.

    MCP_PROJECT_DIR overrides the project directory. Otherwise we use
    cwd at the time the server starts.
    """
    env_global_dir = os.environ.get("CALIBRA_GLOBAL_DIR")
    requested_global_dir = (
        Path(env_global_dir) if env_global_dir is not None else Path.home() / ".calibra"
    )
    if env_global_dir is None:
        try:
            global_dir = _writable_dir(requested_global_dir)
        except OSError:
            global_dir = _writable_dir(Path(tempfile.gettempdir()) / "calibra" / "global")
    else:
        global_dir = requested_global_dir
    project_root = Path(os.environ.get("MCP_PROJECT_DIR", os.getcwd()))
    project_dir = project_root / ".calibra"
    return CalibraConfig(
        global_dir=global_dir,
        project_dir=project_dir,
        load_error_log=global_dir / "load_errors.log",
    )
