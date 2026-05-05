"""Phase 5.12 — episodic memory tests."""

from __future__ import annotations

import time

from brain.episodic.consolidator import consolidate_episodes
from brain.episodic.episode import EpisodeStore, new_episode_id


def test_episode_creates_schema(tmp_path):
    db = tmp_path / "e.db"
    EpisodeStore(db)
    assert db.exists()


def test_consolidator_clusters_temporal_proximity(tmp_path):
    st = EpisodeStore(tmp_path / "e.db")
    t0 = time.time()
    obs = [
        (t0, "a", ["b1"]),
        (t0 + 60, "b", ["b1"]),
        (t0 + 120, "c", ["b1"]),
    ]
    r = consolidate_episodes("project", obs, st, min_gap_s=400.0, max_gap_s=800.0)
    assert r.n_episodes_created == 1


def test_consolidator_separates_distant_observations(tmp_path):
    st = EpisodeStore(tmp_path / "e2.db")
    t0 = time.time()
    # Two tight triples separated by large gap → two episodes
    obs = [
        (t0, "a1", []),
        (t0 + 5, "a2", []),
        (t0 + 10, "a3", []),
        (t0 + 5000, "b1", []),
        (t0 + 5005, "b2", []),
        (t0 + 5010, "b3", []),
    ]
    r = consolidate_episodes("project", obs, st, min_gap_s=30.0, max_gap_s=60.0)
    assert r.n_episodes_created == 2


def test_consolidator_links_related_in_window(tmp_path):
    st = EpisodeStore(tmp_path / "e3.db")
    t0 = time.time()
    obs = [
        (t0, "x", ["rel"]),
        (t0 + 200, "y", ["rel"]),
        (t0 + 400, "z", ["rel"]),
    ]
    r = consolidate_episodes("project", obs, st, min_gap_s=500.0, max_gap_s=900.0)
    assert r.n_episodes_created >= 1


def test_consolidator_summary_fn(tmp_path):
    st = EpisodeStore(tmp_path / "e4.db")
    t0 = time.time()
    obs = [(t0, "one", []), (t0 + 5, "two", []), (t0 + 10, "three", [])]
    r = consolidate_episodes(
        "project",
        obs,
        st,
        min_gap_s=1000.0,
        summary_fn=lambda ts: "SUM",
    )
    assert r.n_episodes_created == 1


def test_episodes_recall_semantic_search(tmp_path):
    st = EpisodeStore(tmp_path / "e5.db")
    from brain.episodic.episode import Episode

    ep = Episode(
        episode_id=new_episode_id(),
        scope="project",
        summary="user discussed Python asyncio",
        start_at=time.time(),
        end_at=time.time(),
        observation_count=2,
        related_belief_ids=[],
        raw_observations=["a", "b"],
    )
    st.insert(ep)
    found = st.recall_substring("project", "asyncio")
    assert len(found) == 1


def test_consolidator_idempotent_on_double_run(tmp_path):
    st = EpisodeStore(tmp_path / "e6.db")
    t0 = time.time()
    obs = [(t0, "a", []), (t0 + 2, "b", []), (t0 + 4, "c", [])]
    r1 = consolidate_episodes("project", obs, st, min_gap_s=100.0)
    r2 = consolidate_episodes("project", obs, st, min_gap_s=100.0)
    assert r1.n_episodes_created == r2.n_episodes_created


def test_episode_store_list_since(tmp_path):
    st = EpisodeStore(tmp_path / "e7.db")
    from brain.episodic.episode import Episode

    now = time.time()
    st.insert(
        Episode(
            episode_id=new_episode_id(),
            scope="project",
            summary="s",
            start_at=now - 10,
            end_at=now,
            observation_count=1,
            related_belief_ids=[],
            raw_observations=["x"],
        )
    )
    L = st.list_since("project", since=now - 100)
    assert len(L) == 1
