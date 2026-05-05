"""BrainStore — hybrid global + per-project HierarchicalNetwork loader.

v1 uses JSON via brain.memory.persistence. Auto-saves every N observations
or every M seconds. Uses fcntl.flock on Linux to prevent corruption when
multiple Calibra processes run on the same machine. If a brain file is
corrupt on load, we log to load_errors.log and start with an empty brain
(do not crash).
"""

from __future__ import annotations
import time
import threading
from enum import Enum
from pathlib import Path
from typing import Optional

from brain.core.hierarchy import HierarchicalNetwork
from brain.mcp.config import CalibraConfig

try:
    import fcntl  # POSIX only
    _HAS_FCNTL = True
except ImportError:  # pragma: no cover
    _HAS_FCNTL = False


class Scope(str, Enum):
    """Where a belief lives. GLOBAL = ~/.calibra/global.json; PROJECT = cwd."""
    GLOBAL = "global"
    PROJECT = "project"


def _load_or_empty(path: Path, error_log: Path, scope: str) -> HierarchicalNetwork:
    """Load from SQLite (Phase 5.10), migrating legacy ``.json`` once if needed."""
    from brain.mcp.sqlite_brain import load_hierarchy_sqlite, maybe_migrate_legacy_json

    maybe_migrate_legacy_json(path, scope)
    if not path.exists():
        return HierarchicalNetwork()
    try:
        return load_hierarchy_sqlite(path, scope)
    except Exception as e:
        try:
            error_log.parent.mkdir(parents=True, exist_ok=True)
            with open(error_log, "a") as f:
                f.write(f"{time.time():.0f} {path}: {type(e).__name__}: {e}\n")
        except OSError:
            pass
        return HierarchicalNetwork()


def _save_with_lock(net: HierarchicalNetwork, path: Path, scope: str) -> None:
    """Save with fcntl.flock when available. SQLite write is atomic (tmp+replace)."""
    from brain.mcp.sqlite_brain import save_hierarchy_sqlite

    path.parent.mkdir(parents=True, exist_ok=True)
    if _HAS_FCNTL:
        lock_path = path.with_suffix(path.suffix + ".lock")
        with open(lock_path, "w") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                save_hierarchy_sqlite(net, path, scope)
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
    else:  # pragma: no cover
        save_hierarchy_sqlite(net, path, scope)


class BrainStore:
    """Holds the global + project HierarchicalNetworks with auto-save.

    Thread-safety: a single RLock guards both networks. Auto-save is
    triggered from observe(), so the caller doesn't need to schedule it.

    Phase 5.9: lazy-load each scope on first access so project-only workloads
    never pull ~/.calibra/global.json into RAM.
    """

    def __init__(self, config: CalibraConfig):
        self.config = config
        self._lock = threading.RLock()
        self._global: Optional[HierarchicalNetwork] = None
        self._project: Optional[HierarchicalNetwork] = None
        self._observations_since_save_global = 0
        self._observations_since_save_project = 0
        self._last_save_global = time.time()
        self._last_save_project = time.time()

    def _ensure_global(self) -> HierarchicalNetwork:
        with self._lock:
            if self._global is None:
                self._global = _load_or_empty(
                    self.config.global_brain_path,
                    self.config.load_error_log,
                    "global",
                )
            return self._global

    def _ensure_project(self) -> HierarchicalNetwork:
        with self._lock:
            if self._project is None:
                self._project = _load_or_empty(
                    self.config.project_brain_path,
                    self.config.load_error_log,
                    "project",
                )
            return self._project

    # ------------------------------------------------------------------
    # Brain access
    # ------------------------------------------------------------------

    def network(self, scope: Scope) -> HierarchicalNetwork:
        return self._ensure_global() if scope == Scope.GLOBAL else self._ensure_project()

    @property
    def global_brain(self) -> HierarchicalNetwork:
        return self._ensure_global()

    @property
    def project_brain(self) -> HierarchicalNetwork:
        return self._ensure_project()

    # ------------------------------------------------------------------
    # Mutation hooks
    # ------------------------------------------------------------------

    def mark_observed(self, scope: Scope) -> None:
        """Bump the per-scope counter and auto-save if thresholds hit."""
        with self._lock:
            if scope == Scope.GLOBAL:
                self._observations_since_save_global += 1
                if self._should_autosave_global():
                    self._save_global()
            else:
                self._observations_since_save_project += 1
                if self._should_autosave_project():
                    self._save_project()

    def _should_autosave_global(self) -> bool:
        return (
            self._observations_since_save_global >= self.config.autosave_observations
            or (time.time() - self._last_save_global) >= self.config.autosave_seconds
        )

    def _should_autosave_project(self) -> bool:
        return (
            self._observations_since_save_project >= self.config.autosave_observations
            or (time.time() - self._last_save_project) >= self.config.autosave_seconds
        )

    def _save_global(self) -> None:
        if self._global is None:
            return
        _save_with_lock(self._global, self.config.global_brain_path, "global")
        self._observations_since_save_global = 0
        self._last_save_global = time.time()

    def _save_project(self) -> None:
        if self._project is None:
            return
        _save_with_lock(self._project, self.config.project_brain_path, "project")
        self._observations_since_save_project = 0
        self._last_save_project = time.time()

    def save_all(self) -> None:
        """Force a save of brains that have been loaded."""
        with self._lock:
            if self._global is not None:
                self._save_global()
            if self._project is not None:
                self._save_project()
