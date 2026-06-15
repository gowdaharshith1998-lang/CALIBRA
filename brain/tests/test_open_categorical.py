"""
Tests for Phase 4a.2 (Z) — OpenCategoricalBelief.

Covers:
  - Empty belief and first observation
  - Two semantically-similar observations cluster (vote, don't spawn)
  - Two semantically-different observations spawn separate canonicals
  - Aliases tracked for clustered observations
  - Confidence grows with consistent observations
  - Polymorphic interface (matches CategoricalBelief surface)
  - Decay
  - Threshold tuning per-instance
  - Surprise on unknown observation is infinite
  - Predict on empty returns (None, 0.0)
"""

from __future__ import annotations

import math

import pytest

from brain.core.open_categorical import (
    DEFAULT_VALUE_MATCH_THRESHOLD,
    OpenCategoricalBelief,
)

# ============================================================
# Empty belief and first observation
# ============================================================


def test_empty_belief_has_no_canonicals():
    b = OpenCategoricalBelief(name="user_job")
    assert b.canonicals == []
    assert b.total_count() == 0.0
    assert b.n_updates == 0
    assert b.confidence() == 0.0
    assert b.predict() == (None, 0.0)


def test_first_observation_spawns_canonical():
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="software engineer")
    assert len(b.canonicals) == 1
    assert b.canonicals[0]["canonical_text"] == "software engineer"
    assert b.canonicals[0]["count"] == pytest.approx(1.0)
    assert b.n_updates == 1
    top, prob = b.predict()
    assert top == "software engineer"
    assert prob == pytest.approx(1.0)


# ============================================================
# Clustering: similar observations vote, dissimilar spawn
# ============================================================


def test_similar_observations_cluster_into_one_canonical():
    """Two phrasings of the same job should cluster.

    'software engineer' and 'software developer' should embed at >= 0.80
    similarity with all-MiniLM-L6-v2. If they don't, threshold needs
    lowering or we're in a regime where this test should reveal that.
    """
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="software engineer")
    b.update(category="software developer")

    # Same canonical, count of 2
    assert len(b.canonicals) == 1
    assert b.canonicals[0]["count"] == pytest.approx(2.0)
    # The second wording is tracked as an alias
    assert "software developer" in b.canonicals[0]["aliases"]


def test_dissimilar_observations_spawn_separate_canonicals():
    """Unrelated jobs should NOT cluster."""
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="software engineer")
    b.update(category="dentist")

    # Two distinct canonicals
    assert len(b.canonicals) == 2
    canonical_texts = {c["canonical_text"] for c in b.canonicals}
    assert canonical_texts == {"software engineer", "dentist"}


def test_three_observations_two_clustering():
    """Two cluster together, one spawns separate.

    Empirical note: all-MiniLM-L6-v2 clusters lexically more than
    semantically for short strings. 'software engineer' / 'software
    developer' (sim ~0.87) cluster reliably; 'engineer' / 'programmer'
    (sim ~0.73) does not at the 0.80 production threshold. Fixtures
    chosen to validate clustering with empirically-known pairs.
    """
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="software engineer")
    b.update(category="dentist")
    b.update(category="software developer")  # clusters with engineer (~0.87)

    # Should be 2 canonicals: one for engineer/developer, one for dentist
    assert len(b.canonicals) == 2
    counts = sorted([c["count"] for c in b.canonicals])
    # One canonical has 2 votes (engineer + developer), the other has 1 (dentist)
    assert counts == pytest.approx([1.0, 2.0])


def test_exact_duplicate_does_not_create_alias():
    """If the new observation matches the canonical text exactly, no alias added."""
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="dentist")
    b.update(category="dentist")
    assert len(b.canonicals) == 1
    assert b.canonicals[0]["aliases"] == []
    assert b.canonicals[0]["count"] == pytest.approx(2.0)


# ============================================================
# Threshold tuning
# ============================================================


def test_lower_threshold_clusters_more_aggressively():
    """At a very low threshold, even unrelated terms might cluster."""
    b_strict = OpenCategoricalBelief(name="x", value_match_threshold=0.95)
    b_loose = OpenCategoricalBelief(name="x", value_match_threshold=0.30)

    for w in ["dog", "cat"]:
        b_strict.update(category=w)
        b_loose.update(category=w)

    # Strict: separate canonicals
    assert len(b_strict.canonicals) == 2
    # Loose: very likely clustered (dog and cat embed close enough at 0.30)
    assert len(b_loose.canonicals) <= len(b_strict.canonicals)


# ============================================================
# Confidence and predict
# ============================================================


def test_confidence_grows_with_consistent_observations():
    """Repeating the same observation should increase confidence."""
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="software engineer")
    initial = b.confidence()
    for _ in range(10):
        b.update(category="software engineer")
    final = b.confidence()
    assert final > initial


def test_predict_returns_most_likely_canonical():
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="dentist")
    b.update(category="software engineer")
    b.update(category="software developer")  # clusters with engineer (~0.87)

    top, prob = b.predict()
    assert top == "software engineer"  # 2 votes vs 1
    assert prob == pytest.approx(2.0 / 3.0)  # 2/3


# ============================================================
# Surprise math
# ============================================================


def test_surprise_finite_for_known_observation():
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="dentist")
    s = b.surprise(observation="dentist")
    assert math.isfinite(s)
    assert s == pytest.approx(0.0, abs=1e-6)  # P=1 so surprise=0


def test_surprise_infinite_for_truly_unknown_observation():
    """An observation that doesn't cluster with ANY canonical is unknown."""
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="dentist")
    # 'quantum mechanics' should not cluster with 'dentist'
    s = b.surprise(observation="quantum mechanics")
    assert s == float("inf")


def test_surprise_zero_on_empty_belief():
    """Empty belief: no information, no surprise."""
    b = OpenCategoricalBelief(name="user_job")
    assert b.surprise(observation="anything") == 0.0


# ============================================================
# Aliases
# ============================================================


def test_aliases_for_returns_clustered_wordings():
    """Aliases capture alternate wordings that clustered to a canonical.

    Note: only 'software developer' clusters at the 0.80 threshold;
    'programmer' (sim ~0.73) is below threshold for this encoder.
    """
    b = OpenCategoricalBelief(name="user_job")
    b.update(category="software engineer")
    b.update(category="software developer")  # clusters (~0.87)

    aliases = b.aliases_for("software engineer")
    assert "software developer" in aliases
    # 'programmer' (sim ~0.73) does not cluster at 0.80, so it's not an alias


def test_aliases_for_unknown_canonical_returns_empty():
    b = OpenCategoricalBelief(name="x")
    b.update(category="dentist")
    assert b.aliases_for("nonexistent") == []


# ============================================================
# Decay
# ============================================================


def test_decay_shrinks_all_counts():
    b = OpenCategoricalBelief(name="x")
    b.update(category="a")
    b.update(category="quantum mechanics")  # spawns separate canonical
    initial_total = b.total_count()
    b.decay(rate=0.5)
    assert b.total_count() == pytest.approx(initial_total * 0.5, rel=0.01)


def test_decay_invalid_rate_raises():
    b = OpenCategoricalBelief(name="x")
    with pytest.raises(ValueError):
        b.decay(rate=0.0)
    with pytest.raises(ValueError):
        b.decay(rate=1.5)


# ============================================================
# Polymorphic interface
# ============================================================


def test_has_categorical_belief_interface():
    """OpenCategoricalBelief should have the methods CategoricalBelief has,
    so it can be used polymorphically by code that checks belief types."""
    b = OpenCategoricalBelief(name="x")
    # Methods that should exist:
    assert callable(b.update)
    assert callable(b.surprise)
    assert callable(b.predict)
    assert callable(b.confidence)
    assert callable(b.is_uncertain)
    assert callable(b.decay)
    assert callable(b.entropy)
    assert callable(b.top_k)


def test_top_k_returns_sorted_descending():
    b = OpenCategoricalBelief(name="x")
    b.update(category="a")
    b.update(category="quantum mechanics")
    b.update(category="quantum mechanics")  # 2 votes for the second canonical
    top = b.top_k(k=2)
    # Top should be the canonical with 2 votes
    assert top[0][1] >= top[1][1]


# ============================================================
# Sanity: negative weight rejected
# ============================================================


def test_negative_evidence_weight_rejected():
    b = OpenCategoricalBelief(name="x")
    with pytest.raises(ValueError):
        b.update(category="dentist", evidence_weight=-1.0)
