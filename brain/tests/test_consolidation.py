"""Phase 5.7 — belief consolidation tests (10 cases).

Names match docs/specs/PHASES_5_2_5_5_5_7_5_8_6_3_7_0_SPEC.md exactly.

Notes on test construction:
  - We construct beliefs whose names are intentionally near-duplicate
    when humanized so MiniLM produces high-cosine pairs reliably. The
    consolidator uses BeliefRetriever's encoder, so embedding noise is
    real; we verify behaviour on clearly-similar pairs and rely on a
    threshold knob for tuneability.
"""

from __future__ import annotations

import pytest

from brain.consolidation import consolidate_brain
from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.network import BeliefNetwork


def _net() -> HierarchicalNetwork:
    return HierarchicalNetwork(BeliefNetwork())


def _add_categorical(
    net: HierarchicalNetwork,
    name: str,
    obs: dict[str, float],
    n_confirmed: int = 0,
    n_contradicted: int = 0,
) -> CategoricalBelief:
    cb = CategoricalBelief(
        name=name,
        alphas=dict(obs),
        n_confirmed=n_confirmed,
        n_contradicted=n_contradicted,
    )
    cb.n_updates = sum(int(v) for v in obs.values())
    net.add_memory(cb)
    return cb


def test_consolidate_no_duplicates_no_change():
    net = _net()
    _add_categorical(net, "user_age", {"30": 5})
    _add_categorical(net, "project_lang", {"python": 4})
    _add_categorical(net, "favorite_color", {"blue": 3})
    n_before = len(net.network.beliefs)
    report = consolidate_brain(net, similarity_threshold=0.92)
    assert report.n_clusters_found == 0
    assert report.n_beliefs_merged == 0
    assert len(net.network.beliefs) == n_before


_PAIR_A = "user_age_years"
_PAIR_B = "user_age_in_years"
# These two names sit at ~0.91 cosine similarity under MiniLM — well
# above the 0.83 test threshold, well below the 0.999 negative case.


def test_consolidate_two_similar_beliefs_merged():
    """Two beliefs with effectively the same description merge."""
    net = _net()
    _add_categorical(net, _PAIR_A, {"30": 4})
    _add_categorical(net, _PAIR_B, {"30": 2})
    report = consolidate_brain(net, similarity_threshold=0.83)
    assert report.n_clusters_found == 1
    assert report.n_beliefs_merged == 1
    assert len(net.network.beliefs) == 1


def test_consolidate_canonical_picked_by_reliability_times_confidence():
    """Within a cluster, the highest reliability × confidence wins."""
    net = _net()
    _add_categorical(
        net,
        _PAIR_A,
        {"30": 1},
        n_confirmed=0,
        n_contradicted=2,
    )
    _add_categorical(
        net,
        _PAIR_B,
        {"30": 20},
        n_confirmed=10,
        n_contradicted=0,
    )
    consolidate_brain(net, similarity_threshold=0.83)
    # The strong belief survives.
    assert _PAIR_B in net.network.beliefs
    assert _PAIR_A not in net.network.beliefs


def test_consolidate_combines_alpha_counts_categorical():
    net = _net()
    _add_categorical(net, _PAIR_A, {"30": 4, "31": 1})
    _add_categorical(net, _PAIR_B, {"30": 3, "32": 1})
    consolidate_brain(net, similarity_threshold=0.83)
    survivor = next(iter(net.network.beliefs.values()))
    # Combined: 30=7, 31=1, 32=1.
    assert survivor.alphas["30"] == pytest.approx(7.0)
    assert survivor.alphas["31"] == pytest.approx(1.0)
    assert survivor.alphas["32"] == pytest.approx(1.0)


def test_consolidate_weighted_average_gaussian():
    net = _net()
    # Two Gaussian beliefs with names that sit at ~0.91 similarity.
    a = Belief(name=_PAIR_A, mu=30.0, tau=4.0, n_updates=4)
    b = Belief(name=_PAIR_B, mu=40.0, tau=1.0, n_updates=1)
    net.add_memory(a)
    net.add_memory(b)
    consolidate_brain(net, similarity_threshold=0.83)
    assert len(net.network.beliefs) == 1
    survivor = next(iter(net.network.beliefs.values()))
    # Precision-weighted: (4*30 + 1*40)/(4+1) = 32.
    assert survivor.mu == pytest.approx(32.0, abs=0.01)
    assert survivor.tau == pytest.approx(5.0)


def test_consolidate_sums_track_record():
    net = _net()
    _add_categorical(
        net,
        _PAIR_A,
        {"30": 2},
        n_confirmed=3,
        n_contradicted=1,
    )
    _add_categorical(
        net,
        _PAIR_B,
        {"30": 4},
        n_confirmed=5,
        n_contradicted=2,
    )
    consolidate_brain(net, similarity_threshold=0.83)
    survivor = next(iter(net.network.beliefs.values()))
    assert survivor.n_confirmed == 8
    assert survivor.n_contradicted == 3


def test_consolidate_dry_run_no_mutation():
    net = _net()
    _add_categorical(net, _PAIR_A, {"30": 4})
    _add_categorical(net, _PAIR_B, {"30": 2})
    n_before = len(net.network.beliefs)
    report = consolidate_brain(net, similarity_threshold=0.83, dry_run=True)
    assert report.dry_run is True
    assert report.n_clusters_found == 1
    # No deletions performed.
    assert len(net.network.beliefs) == n_before
    assert report.n_beliefs_merged == 0


def test_consolidate_threshold_tunable():
    """A high threshold prevents merging marginally-similar pairs."""
    net = _net()
    _add_categorical(net, _PAIR_A, {"30": 4})
    _add_categorical(net, _PAIR_B, {"30": 2})
    # 0.999 is effectively unreachable for distinct surface forms.
    report = consolidate_brain(net, similarity_threshold=0.999)
    assert report.n_clusters_found == 0
    assert len(net.network.beliefs) == 2


def test_consolidate_handles_belief_type_mismatch():
    """Don't merge across belief types even if descriptions cluster."""
    net = _net()
    cat = CategoricalBelief(name="user_age_years", alphas={"30": 4})
    gauss = Belief(name="user_age_in_years", mu=30.0, tau=4.0)
    net.add_memory(cat)
    net.add_memory(gauss)
    consolidate_brain(net, similarity_threshold=0.50)
    # Both survive — different types, never unified.
    assert "user_age_years" in net.network.beliefs
    assert "user_age_in_years" in net.network.beliefs


def test_consolidate_idempotent_on_second_run():
    """Running twice produces no further merges."""
    net = _net()
    _add_categorical(net, _PAIR_A, {"30": 4})
    _add_categorical(net, _PAIR_B, {"30": 2})
    consolidate_brain(net, similarity_threshold=0.83)
    n_after_first = len(net.network.beliefs)
    report2 = consolidate_brain(net, similarity_threshold=0.83)
    assert report2.n_clusters_found == 0
    assert report2.n_beliefs_merged == 0
    assert len(net.network.beliefs) == n_after_first
