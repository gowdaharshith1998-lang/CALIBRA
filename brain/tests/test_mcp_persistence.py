"""Phase 6.0 — BrainStore (hybrid global+project) persistence tests."""

import json
import time
from pathlib import Path

import pytest

from brain.core.belief import Belief
from brain.mcp.config import CalibraConfig
from brain.mcp.persistence import BrainStore, Scope


def _cfg(tmp_path: Path, autosave_obs: int = 10, autosave_sec: float = 60.0) -> CalibraConfig:
    return CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=autosave_obs,
        autosave_seconds=autosave_sec,
        load_error_log=tmp_path / "errors.log",
    )


def test_global_and_project_brains_are_independent(tmp_path):
    store = BrainStore(_cfg(tmp_path))
    store.global_brain.add_memory(Belief(name="g1", mu=1.0, tau=1.0))
    store.project_brain.add_memory(Belief(name="p1", mu=2.0, tau=1.0))
    assert "g1" in store.global_brain.network.beliefs
    assert "p1" in store.project_brain.network.beliefs
    assert "g1" not in store.project_brain.network.beliefs
    assert "p1" not in store.global_brain.network.beliefs


def test_load_returns_empty_when_no_file(tmp_path):
    store = BrainStore(_cfg(tmp_path))
    assert len(store.global_brain.network.beliefs) == 0
    assert len(store.project_brain.network.beliefs) == 0


def test_save_and_round_trip_via_mark_observed(tmp_path):
    cfg = _cfg(tmp_path, autosave_obs=1, autosave_sec=999)  # save every observation
    store = BrainStore(cfg)
    store.project_brain.add_memory(Belief(name="x", mu=5.0, tau=1.0))
    store.mark_observed(Scope.PROJECT)
    assert cfg.project_brain_path.exists()

    # Reload in a fresh store and verify the belief survived
    store2 = BrainStore(cfg)
    assert "x" in store2.project_brain.network.beliefs
    assert store2.project_brain.network.beliefs["x"].mu == 5.0


def test_corrupt_db_is_logged_not_crashed(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_brain_path.write_bytes(b"not a sqlite database")
    store = BrainStore(cfg)
    # No crash, empty brain returned.
    assert len(store.project_brain.network.beliefs) == 0
    assert cfg.load_error_log.exists()
    assert "project.db" in cfg.load_error_log.read_text()


def test_autosave_triggers_after_n_observations(tmp_path):
    cfg = _cfg(tmp_path, autosave_obs=3, autosave_sec=999)
    store = BrainStore(cfg)
    store.project_brain.add_memory(Belief(name="a", mu=1.0, tau=1.0))
    store.mark_observed(Scope.PROJECT)
    store.mark_observed(Scope.PROJECT)
    assert not cfg.project_brain_path.exists()
    store.mark_observed(Scope.PROJECT)
    assert cfg.project_brain_path.exists()


def test_autosave_triggers_after_seconds(tmp_path):
    cfg = _cfg(tmp_path, autosave_obs=999, autosave_sec=0.0)
    store = BrainStore(cfg)
    store.project_brain.add_memory(Belief(name="a", mu=1.0, tau=1.0))
    store.mark_observed(Scope.PROJECT)
    assert cfg.project_brain_path.exists()


def test_save_all_persists_both(tmp_path):
    cfg = _cfg(tmp_path)
    store = BrainStore(cfg)
    store.global_brain.add_memory(Belief(name="g", mu=1.0, tau=1.0))
    store.project_brain.add_memory(Belief(name="p", mu=2.0, tau=1.0))
    store.save_all()
    assert cfg.global_brain_path.exists()
    assert cfg.project_brain_path.exists()
    s2 = BrainStore(cfg)
    assert "g" in s2.global_brain.network.beliefs
    assert "p" in s2.project_brain.network.beliefs
