"""Calibra MCP config — paths, scope rules, extraction settings."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import os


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
        return self.global_dir / "global.json"

    @property
    def project_brain_path(self) -> Path:
        return self.project_dir / "project.json"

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


def default_config() -> CalibraConfig:
    """Build a CalibraConfig from env vars + sensible defaults.

    MCP_PROJECT_DIR overrides the project directory. Otherwise we use
    cwd at the time the server starts.
    """
    global_dir = Path(os.environ.get("CALIBRA_GLOBAL_DIR", Path.home() / ".calibra"))
    project_root = Path(os.environ.get("MCP_PROJECT_DIR", os.getcwd()))
    project_dir = project_root / ".calibra"
    return CalibraConfig(global_dir=global_dir, project_dir=project_dir)
