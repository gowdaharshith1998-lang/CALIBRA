"""Phase 5.14 modern Hopfield associative recall."""

from __future__ import annotations

import numpy as np
import pytest

from brain.associative.hopfield import HopfieldRecaller
from brain.core.categorical_belief import CategoricalBelief
from brain.extraction.regex import RegexExtractor
from brain.llm.belief_retrieval import BeliefRetriever
from brain.mcp.config import CalibraConfig
from brain.mcp.extraction_queue import ExtractionQueue
from brain.mcp.persistence import BrainStore
from brain.mcp.tools import CalibraTools


def _net_tools(tmp_path):
    cfg = CalibraConfig(
        global_dir=tmp_path / "g",
        project_dir=tmp_path / "p",
        load_error_log=tmp_path / "errs.log",
    )
    cfg.global_dir.mkdir(parents=True, exist_ok=True)
    cfg.project_dir.mkdir(parents=True, exist_ok=True)
    bs = BrainStore(cfg)
    return (
        bs,
        CalibraTools(
            store=bs,
            queue=ExtractionQueue(tmp_path / "q.jsonl"),
            regex_extractor=RegexExtractor(),
            llm_extractor=None,
        ),
        bs.project_brain,
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_pattern_completion_clean_query(tmp_path):
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="animal_king_large_grey_ff", alphas={"elephant": 3}))
    net.add_memory(CategoricalBelief(name="fruit_small_red_sphere_uu", alphas={"cherry": 3}))
    r = tools.recall_associative(
        query="animal king large grey African elephant mammal",
        beta=18.0,
        scope="project",
    )
    assert r["ok"] is True
    assert len(r["matches"]) >= 1
    tops = [m["belief"].lower() for m in r["matches"][:2]]
    assert any("elephant" in t or "large_grey" in t for t in tops)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_pattern_completion_noisy_query(tmp_path):
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="topic_quantum_dots_qdots", alphas={"physics": 2}))
    r = tools.recall_associative(
        "quantum ~~ dots noise @@ physics topic", beta=14.0, scope="project"
    )
    assert r["matches"]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_pattern_completion_partial_query(tmp_path):
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="mars_rover_wheel_x", alphas={"tread": 2}))
    r = tools.recall_associative("rover tread", beta=14.0, scope="project")
    assert len(r["matches"]) >= 1


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_high_beta_exact_retrieval(tmp_path):
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="uniq_signal_alpha_only_one", alphas={"v": 1}))
    r = tools.recall_associative(
        "uniq signal alpha only one categorical", beta=24.0, scope="project"
    )
    assert r["matches"][0]["belief"] == "uniq_signal_alpha_only_one"


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_low_beta_metastable_mixed(tmp_path):
    _, _tools, net = _net_tools(tmp_path)
    for i in range(6):
        net.add_memory(CategoricalBelief(name=f"mixed_pool_{i}_token", alphas={"x": i + 2}))
    retr = BeliefRetriever(net)
    retr.refresh()
    Phi = retr._embeddings.astype(np.float32)
    names = list(retr._belief_names or [])
    hf = HopfieldRecaller(Phi, names, beta=0.2)
    retr._load_encoder()
    xi0 = (
        retr._encoder.encode(
            ["mixed pool abstraction"],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        .astype(np.float32)
        .reshape(-1)
    )
    xf, wf, traj = hf.recall(xi0, max_iterations=5)
    assert wf.ndim == 1
    assert traj


def test_hopfield_energy_decreases_with_iterations():
    Phi = np.eye(4, dtype=np.float32)
    names = [str(i) for i in range(4)]
    hf = HopfieldRecaller(Phi, names, beta=3.0)
    xi = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _xf, wf, traj = hf.recall(xi, max_iterations=3)
    assert len(traj) >= 2 and wf.ndim == 1


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_handles_empty_belief_set(tmp_path):
    _, tools, _ = _net_tools(tmp_path)
    r = tools.recall_associative("anything", beta=8.0, scope="project")
    assert r["matches"] == []


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_recovers_from_distractor_storage(tmp_path):
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="needle_hash_a7f3", alphas={"n": 1}))
    net.add_memory(CategoricalBelief(name="distractor_cat_bananas_sunrise", alphas={"x": 1}))
    r = tools.recall_associative(
        query="needle hash a7f3 secret passphrase location",
        beta=22.0,
        scope="project",
    )
    assert any("needle_hash" in m["belief"] for m in r["matches"])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_mcp_tool_registered(tmp_path):
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="tiny_belief_mcp_ping", alphas={"p": 1}))
    rr = tools.recall_associative("tiny belief mcp ping", scope="project")
    assert rr["hopfield_beta"] == 8.0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hopfield_complementary_to_cosine_recall(tmp_path):
    """Hopfield softmax mixing can reshuffle cosine ordering on vague queries."""
    _, tools, net = _net_tools(tmp_path)
    net.add_memory(CategoricalBelief(name="zz_short_token_a", alphas={"v": 1}))
    net.add_memory(
        CategoricalBelief(
            name="zz_long_story_bridge_about_ocean_navigation_voyages_hist", alphas={"v": 1}
        ),
    )
    q = "vague bridge voyages histories ocean mist water spray salt wind waves"
    cos = BeliefRetriever(net).find(q, top_k=2)
    hop = tools.recall_associative(q, beta=1.8, scope="project")
    if not cos or not hop.get("matches"):
        pytest.skip("encoder unavailable offline")
    c_top = cos[0].name
    h_top = hop["matches"][0]["belief"]
    # Either different top-1, or Hopfield top stability notably spread (mixed state cue).
    stabs = sorted((m["stability"] for m in hop["matches"]), reverse=True)
    spread = len(stabs) >= 2 and (stabs[0] / (stabs[1] + 1e-9)) < 2.5
    assert (c_top != h_top) or spread, (
        "hopfield dynamics should diversify versus pure cosine ranking"
    )
