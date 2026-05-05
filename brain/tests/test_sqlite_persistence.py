"""Phase 5.10 — SQLite brain store + JSON migration."""

from pathlib import Path

from brain.core.belief import Belief
from brain.core.hierarchy import HierarchicalNetwork
from brain.memory.persistence import save_hierarchy
from brain.mcp.config import CalibraConfig
from brain.mcp.persistence import BrainStore, Scope
from brain.mcp.sqlite_brain import load_hierarchy_sqlite, maybe_migrate_legacy_json


def test_migration_creates_db_and_backup(tmp_path: Path) -> None:
    legacy = tmp_path / "project.json"
    save_hierarchy(HierarchicalNetwork(), legacy)
    db = tmp_path / "project.db"
    maybe_migrate_legacy_json(db, "project")
    assert db.exists()
    assert (tmp_path / "project.json.backup").exists()
    h = load_hierarchy_sqlite(db, "project")
    assert len(h.network.beliefs) == 0


def test_store_round_trip_sqlite(tmp_path: Path) -> None:
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=1,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "e.log",
    )
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    store = BrainStore(cfg)
    store.project_brain.add_memory(Belief(name="z", mu=3.0, tau=1.0))
    store.mark_observed(Scope.PROJECT)
    assert cfg.project_brain_path.suffix == ".db"
    s2 = BrainStore(cfg)
    assert s2.project_brain.network.beliefs["z"].mu == 3.0
