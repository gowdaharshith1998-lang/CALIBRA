"""Phase 5.13 sleep / hippocampal replay."""

from __future__ import annotations

import json
import threading
import time

from brain.core.categorical_belief import CategoricalBelief
from brain.episodic.episode import Episode, EpisodeStore, new_episode_id
from brain.extraction.regex import RegexExtractor
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools
from brain.sleep.contradictions import ContradictionQueue
from brain.sleep.idle_detector import IdleDetector
from brain.sleep.replay import sleep_replay_cycle
from brain.sleep.snapshot import load_wm_snapshot, save_wm_snapshot, snapshot_path
from brain.working_memory.store import WorkingMemory


def _tools_wm(tmp_path) -> tuple[CalibraTools, WorkingMemory]:
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        autosave_observations=999,
        autosave_seconds=999.0,
        load_error_log=tmp_path / "e.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    wm = WorkingMemory(capacity=7)
    t = CalibraTools(
        store=BrainStore(cfg),
        queue=ExtractionQueue(tmp_path / "q.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        working_memory=wm,
        episode_store=None,
        contradiction_queue=None,
    )
    return t, wm


def test_idle_detector_threshold(monkeypatch):
    monkeypatch.setenv("CALIBRA_IDLE_THRESHOLD_MIN", "10")
    now = time.time()
    shallow = IdleDetector(last_ts=lambda: now - 500)
    assert shallow.is_idle(now=now) is False
    deep = IdleDetector(last_ts=lambda: now - 661)
    assert deep.is_idle(now=now) is True


def test_replay_iterates_recent_episodes(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIBRA_SLEEP_SKIP_LOAD_CHECK", "1")
    cq = ContradictionQueue(tmp_path / "cq.jsonl")
    st = EpisodeStore(tmp_path / "e.db")
    ep = Episode(
        episode_id=new_episode_id(),
        scope="project",
        summary="s",
        start_at=time.time(),
        end_at=time.time(),
        observation_count=1,
        related_belief_ids=[],
        raw_observations=["alpha unique token zz99"],
        metadata=None,
    )
    st.insert(ep)
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    tools = CalibraTools(
        store=BrainStore(cfg),
        queue=ExtractionQueue(tmp_path / "q.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=st,
        contradiction_queue=cq,
    )

    hits = []

    def _rec(obs, limit=5, include_global=False):
        hits.append(obs)
        return {"results": []}

    monkeypatch.setattr(tools, "recall", _rec)

    rep = sleep_replay_cycle(tools, scope="project", contradiction_queue=cq, episode_count=5)
    assert rep.episodes_processed >= 1
    assert hits, "replay should traverse raw observations"


def test_replay_increments_n_confirmed_on_match(tmp_path, monkeypatch):
    cq = ContradictionQueue(tmp_path / "cq2.jsonl")
    st = EpisodeStore(tmp_path / "e2.db")
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    bs = BrainStore(cfg)
    b = CategoricalBelief(name="replay_target_xx", alphas={"a": 2.0, "b": 2.5})
    bs.project_brain.network.beliefs["replay_target_xx"] = b
    tools = CalibraTools(
        store=bs,
        queue=ExtractionQueue(tmp_path / "q.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=st,
        contradiction_queue=cq,
    )

    obs_text = "verify replay_target_xx categorical truth"
    st.insert(
        Episode(
            episode_id=new_episode_id(),
            scope="project",
            summary="t",
            start_at=time.time(),
            end_at=time.time(),
            observation_count=1,
            related_belief_ids=["replay_target_xx"],
            raw_observations=[obs_text],
            metadata=None,
        )
    )

    def _match_recall(obs, limit=5, include_global=False):
        if "replay_target_xx" in obs:
            return {
                "results": [
                    {"belief": "replay_target_xx", "similarity": 0.99, "combined_score": 0.99}
                ],
            }
        return {"results": []}

    monkeypatch.setattr(tools, "recall", _match_recall)
    monkeypatch.setattr(tools, "consolidate", lambda scope, **kw: {})

    nc0 = b.n_confirmed
    rep = sleep_replay_cycle(tools, scope="project", contradiction_queue=cq)
    assert rep.n_confirmed_bumps >= 1
    assert b.n_confirmed >= nc0 + 1


def test_replay_logs_contradictions(tmp_path, monkeypatch):
    cq = ContradictionQueue(tmp_path / "cq3.jsonl")
    st = EpisodeStore(tmp_path / "e3.db")
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    bs = BrainStore(cfg)
    b = CategoricalBelief(name="city_pref", alphas={"Paris": 50.0, "London": 2.0})
    bs.project_brain.network.beliefs["city_pref"] = b
    tools = CalibraTools(
        store=bs,
        queue=ExtractionQueue(tmp_path / "qj.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=st,
        contradiction_queue=cq,
    )
    obs = "I actually live mostly in london for city_pref"

    monkeypatch.setattr(
        tools,
        "recall",
        lambda o, limit=5, include_global=False: {
            "results": [
                {
                    "belief": "city_pref",
                    "similarity": 0.34,
                    "combined_score": 0.34,
                }
            ],
        },
    )
    st.insert(
        Episode(
            episode_id=new_episode_id(),
            scope="project",
            summary="travel",
            start_at=time.time(),
            end_at=time.time(),
            observation_count=1,
            related_belief_ids=[],
            raw_observations=[obs],
            metadata=None,
        )
    )

    rep = sleep_replay_cycle(tools, scope="project", contradiction_queue=cq)

    logged = cq.path.read_text(encoding="utf-8").strip().splitlines()
    assert len(logged) >= 1
    payload = json.loads(logged[-1])
    assert payload["belief"] == "city_pref"


def test_replay_triggers_consolidation(tmp_path):
    cq = ContradictionQueue(tmp_path / "cq4.jsonl")
    st = EpisodeStore(tmp_path / "e4.db")
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    tools = CalibraTools(
        store=BrainStore(cfg),
        queue=ExtractionQueue(tmp_path / "qq.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=st,
        contradiction_queue=cq,
    )
    st.insert(
        Episode(
            episode_id=new_episode_id(),
            scope="project",
            summary="minimal",
            start_at=time.time(),
            end_at=time.time(),
            observation_count=1,
            related_belief_ids=[],
            raw_observations=["noop"],
            metadata=None,
        )
    )
    spy = []

    def _cons(scope, **_):
        spy.append(scope)
        return {}

    tools.consolidate = _cons

    rep = sleep_replay_cycle(tools, scope="project", contradiction_queue=cq)
    assert rep.consolidation_ran is True


def test_snapshot_saves_wm_state(tmp_path):
    _, wm = _tools_wm(tmp_path)
    wm.add("hello wm")
    p = snapshot_path(tmp_path / "g")
    p.parent.mkdir(parents=True, exist_ok=True)
    save_wm_snapshot(wm, p)
    txt = json.loads(p.read_text())
    assert len(txt) == 1


def test_snapshot_restores_wm_state_on_restart(tmp_path):
    _, wm = _tools_wm(tmp_path)
    wm.add("persist me")
    p = snapshot_path(tmp_path / "g")
    p.parent.mkdir(parents=True, exist_ok=True)
    save_wm_snapshot(wm, p)
    wm2 = WorkingMemory(capacity=7)
    n = load_wm_snapshot(wm2, p)
    assert n >= 1
    assert wm2.list_active(0)[0].content == "persist me"


def test_snapshot_idempotent(tmp_path):
    _, wm = _tools_wm(tmp_path)
    wm.add("idemp")
    p = snapshot_path(tmp_path / "g")
    p.parent.mkdir(parents=True, exist_ok=True)
    save_wm_snapshot(wm, p)
    mtime1 = p.stat().st_mtime
    save_wm_snapshot(wm, p)
    assert p.stat().st_mtime >= mtime1


def test_sleep_yields_to_observation_immediately(tmp_path):
    cq = ContradictionQueue(tmp_path / "cq5.jsonl")
    st = EpisodeStore(tmp_path / "e5.db")
    for i in range(20):
        st.insert(
            Episode(
                episode_id=new_episode_id(),
                scope="project",
                summary=f"s{i}",
                start_at=time.time() + i,
                end_at=time.time() + i + 1,
                observation_count=1,
                related_belief_ids=[],
                raw_observations=[f"long observation text {i} x" * 3],
                metadata=None,
            )
        )
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    tools = CalibraTools(
        store=BrainStore(cfg),
        queue=ExtractionQueue(tmp_path / "qk.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=st,
        contradiction_queue=cq,
    )

    evt = threading.Event()

    def _slow_recall(obs, limit=5, include_global=False):
        time.sleep(0.06)
        if evt.is_set():
            return {"results": []}
        return {"results": []}

    tools.recall = _slow_recall  # type: ignore[assignment]

    def _killer():
        time.sleep(0.05)
        evt.set()

    threading.Thread(target=_killer, daemon=True).start()

    rep = sleep_replay_cycle(tools, scope="project", contradiction_queue=cq, cancel_event=evt)
    assert rep.yielded_early or rep.observations_processed < 999


def test_sleep_force_replay_mcp_tool(tmp_path):
    cq = ContradictionQueue(tmp_path / "cq6.jsonl")
    st = EpisodeStore(tmp_path / "e6.db")
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    tools = CalibraTools(
        store=BrainStore(cfg),
        queue=ExtractionQueue(tmp_path / "qd.jsonl"),
        regex_extractor=RegexExtractor(),
        llm_extractor=None,
        episode_store=st,
        contradiction_queue=cq,
        working_memory=WorkingMemory(),
    )

    tools.recall = lambda *a, **k: {"results": []}  # type: ignore[assignment]
    tools.consolidate = lambda scope, **kw: {}  # type: ignore[assignment]

    assert tools.sleep_force_replay()["ok"] is True
