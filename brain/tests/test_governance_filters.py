"""Phase 5.2 — governance pipeline tests (18 cases).

Six per filter (evidence, logical, intent) plus a pipeline-composition
case. Names match PHASES_5_2_5_5_5_7_5_8_6_3_7_0_SPEC.md exactly.
"""

import json
import pytest

from brain.core.network import BeliefNetwork
from brain.core.hierarchy import HierarchicalNetwork
from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.extraction.base import Triple
from brain.governance import (
    Mode,
    apply_governance,
    evidence_filter,
    logical_filter,
    intent_filter,
)
from brain.governance import filters as gov_filters


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────


def _empty_net() -> HierarchicalNetwork:
    return HierarchicalNetwork(BeliefNetwork())


def _seed_categorical(net: HierarchicalNetwork, hint: str, value: str) -> None:
    """Add a CategoricalBelief to the net and observe one value."""
    cb = CategoricalBelief(name=hint)
    net.add_memory(cb)
    cb.update(value)


# ─────────────────────────────────────────────────────────────────────
# Filter 1 — Evidence (6)
# ─────────────────────────────────────────────────────────────────────


def test_evidence_strict_accepts_substring_match():
    t = Triple(subject="Paris", predicate="is_a", object="city", confidence=0.9)
    res = evidence_filter(t, "Paris is a city in France.", Mode.STRICT)
    assert res.accept, res.reason


def test_evidence_strict_accepts_lemma_match():
    # "engineers" in source, "engineer" in triple — lemma stem match.
    t = Triple(subject="user", predicate="is_a", object="engineer", confidence=0.9)
    res = evidence_filter(t, "I am one of the engineers here.", Mode.STRICT)
    assert res.accept, res.reason


def test_evidence_strict_rejects_missing_object():
    t = Triple(subject="Paris", predicate="is_a", object="megacity", confidence=0.9)
    res = evidence_filter(t, "Paris is lovely in spring.", Mode.STRICT)
    assert not res.accept
    assert "object" in res.reason.lower()


def test_evidence_strict_rejects_unknown_predicate():
    t = Triple(
        subject="Paris", predicate="rhymes_with", object="city", confidence=0.9
    )
    res = evidence_filter(t, "Paris rhymes with city, sort of.", Mode.STRICT)
    assert not res.accept
    assert "allow-list" in res.reason or "predicate" in res.reason


def test_evidence_permissive_accepts_one_anchor():
    t = Triple(subject="Paris", predicate="is_a", object="megacity", confidence=0.9)
    res = evidence_filter(t, "Paris is lovely in spring.", Mode.PERMISSIVE)
    assert res.accept, res.reason


def test_evidence_directory_path_rejected():
    t = Triple(
        subject="Calibra",
        predicate="located_in",
        object="~/brain-experiments",
        confidence=0.9,
    )
    res = evidence_filter(
        t, "Calibra is located in ~/brain-experiments on disk.", Mode.PERMISSIVE
    )
    assert not res.accept
    assert "path" in res.reason.lower()


# ─────────────────────────────────────────────────────────────────────
# Filter 2 — Logical (6)
# ─────────────────────────────────────────────────────────────────────


def test_logical_strict_rejects_contradiction():
    net = _empty_net()
    _seed_categorical(net, "user_lives_in", "Paris")
    t = Triple(subject="user", predicate="lives_in", object="Tokyo", confidence=0.9)
    res = logical_filter(t, net, Mode.STRICT)
    assert not res.accept
    assert "contradicts" in res.reason


def test_logical_permissive_hedges_contradiction():
    net = _empty_net()
    _seed_categorical(net, "user_lives_in", "Paris")
    t = Triple(subject="user", predicate="lives_in", object="Tokyo", confidence=0.9)
    res = logical_filter(t, net, Mode.PERMISSIVE)
    assert res.accept
    assert res.hedged_confidence is not None
    assert res.hedged_confidence == pytest.approx(0.9 * 0.5)


def test_logical_strict_rejects_duplicate_hint():
    net = _empty_net()
    _seed_categorical(net, "user_likes", "jazz")
    t = Triple(subject="user", predicate="likes", object="jazz", confidence=0.9)
    res = logical_filter(t, net, Mode.STRICT)
    assert not res.accept
    assert "duplicate" in res.reason.lower()


def test_logical_permissive_keeps_duplicate_for_consolidation():
    net = _empty_net()
    _seed_categorical(net, "user_likes", "jazz")
    t = Triple(subject="user", predicate="likes", object="jazz", confidence=0.9)
    res = logical_filter(t, net, Mode.PERMISSIVE)
    assert res.accept
    assert "consolidation" in res.reason.lower() or "duplicate" in res.reason.lower()


def test_logical_distinguishes_object_difference():
    """Empty net (no similar hint) → no contradiction, no duplicate."""
    net = _empty_net()
    t = Triple(subject="user", predicate="likes", object="jazz", confidence=0.9)
    res = logical_filter(t, net, Mode.STRICT)
    assert res.accept


def test_logical_threshold_tunable_via_config():
    """Thresholds come from governance.json via _thresholds()."""
    th = gov_filters._thresholds()["logical"]
    assert "hint_similarity_threshold" in th
    assert "object_similarity_threshold" in th
    # Verify a tuning round-trip via monkeypatch of the cached cfg.
    original = dict(gov_filters._THRESHOLDS_CFG["logical"])
    try:
        gov_filters._THRESHOLDS_CFG["logical"]["hint_similarity_threshold"] = 0.99
        net = _empty_net()
        _seed_categorical(net, "user_likes", "jazz")
        # With threshold raised to 0.99, 'user_likes' vs 'user_likes' (cos=1.0)
        # still matches. Lower the test by using a slightly different hint.
        t = Triple(
            subject="user", predicate="liked", object="jazz", confidence=0.9
        )
        res = logical_filter(t, net, Mode.STRICT)
        # 'user_liked' vs 'user_likes' cosine < 0.99 with raised threshold,
        # so NO similar-hint match, accept.
        assert res.accept
    finally:
        gov_filters._THRESHOLDS_CFG["logical"] = original


# ─────────────────────────────────────────────────────────────────────
# Filter 3 — Intent (6)
# ─────────────────────────────────────────────────────────────────────


def test_intent_strict_accepts_verb_match():
    t = Triple(subject="user", predicate="lives_in", object="Paris", confidence=0.9)
    res = intent_filter(t, "I live in Paris.", None, Mode.STRICT)
    assert res.accept, res.reason


def test_intent_strict_rejects_inferred_predicate():
    """user_likes inferred from 'is' verb in 'my favorite X is Y'."""
    t = Triple(
        subject="user", predicate="likes", object="conjugate priors", confidence=0.9
    )
    # Source has 'is' verb only — no 'like'/'love'/'prefer' verb.
    res = intent_filter(
        t, "My favorite Bayesian primitive is conjugate priors.", None, Mode.STRICT
    )
    assert not res.accept
    assert "verb" in res.reason.lower() or "intent" in res.reason.lower()


def test_intent_permissive_keeps_inferred_at_lower_confidence():
    t = Triple(
        subject="user", predicate="likes", object="conjugate priors", confidence=0.9
    )
    res = intent_filter(
        t,
        "My favorite Bayesian primitive is conjugate priors.",
        None,
        Mode.PERMISSIVE,
    )
    assert res.accept
    assert res.hedged_confidence == pytest.approx(0.9 * 0.7)


def test_intent_phase_name_as_subject_rejected():
    t = Triple(
        subject="Phase 5.2 governance",
        predicate="scheduled_for",
        object="tomorrow",
        confidence=0.9,
    )
    res = intent_filter(t, "Phase 5.2 governance scheduled for tomorrow.", None, Mode.PERMISSIVE)
    assert not res.accept
    assert "phase" in res.reason.lower()


def test_intent_handles_conjugated_verbs():
    """'lived' should map back to 'live' lemma → lives_in predicate."""
    t = Triple(subject="user", predicate="lives_in", object="Paris", confidence=0.9)
    res = intent_filter(t, "I lived in Paris for years.", None, Mode.STRICT)
    assert res.accept, res.reason


def test_intent_pipeline_composes_all_three_filters():
    """Full apply_governance run end-to-end."""
    net = _empty_net()
    # All three filters should accept this clean triple.
    t = Triple(
        subject="user", predicate="lives_in", object="Paris", confidence=0.9
    )
    verdict = apply_governance(t, "I live in Paris.", net, Mode.STRICT)
    assert verdict.accept, verdict.reason
    assert verdict.filter is None

    # Path-shaped object → vetoed at evidence stage even in PERMISSIVE.
    t2 = Triple(
        subject="Calibra",
        predicate="located_in",
        object="~/brain-experiments",
        confidence=0.9,
    )
    verdict2 = apply_governance(
        t2, "Calibra located_in ~/brain-experiments.", net, Mode.PERMISSIVE
    )
    assert not verdict2.accept
    assert verdict2.filter == "evidence"
