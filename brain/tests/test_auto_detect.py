"""
Phase 4c.2 — auto-detect confirmations / contradictions on update().

Three per-belief-type matching policies drive n_confirmed / n_contradicted
counters automatically during update() / observe(), so reliability tracks
evidence quality without manual confirm() / contradict() calls:

  - NIG-Gaussian: surprise threshold (log(2.0) confirm, log(20.0) contradict)
  - Categorical:  mode-match confirms, rare category (< 1/(2N)) contradicts
  - OpenCategorical: high-similarity routing (>= 0.85) confirms, novel
                     canonical contradicts
"""

import math

import pytest

from brain.core.belief import Belief
from brain.core.categorical_belief import CategoricalBelief
from brain.core.open_categorical import OpenCategoricalBelief

# ============================================================
# NIG-Gaussian (Belief)
# ============================================================


def test_nig_low_surprise_increments_confirmed():
    """Update with value close to mean increments n_confirmed."""
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    # Establish a tight belief around 10.0
    for _ in range(10):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    n_before = b.n_confirmed
    # Another value right on the mean → low surprise → CONFIRMING
    b.update(evidence_value=10.0, evidence_precision=1.0)
    assert b.n_confirmed == n_before + 1


def test_nig_high_surprise_increments_contradicted():
    """Update with extreme value increments n_contradicted."""
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(10):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    n_before = b.n_contradicted
    # Far from the established mean → high surprise → CONTRADICTING
    b.update(evidence_value=10000.0, evidence_precision=1.0)
    assert b.n_contradicted == n_before + 1


def test_nig_middling_surprise_no_change():
    """Moderate value (between log(2) and log(20)) leaves both counters unchanged."""
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(10):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    confirmed_before = b.n_confirmed
    contradicted_before = b.n_contradicted
    # Find a value with surprise in (log(2), log(20)):
    # surprise = 0.5 * tau * (x - mu)^2 - 0.5 * log(tau / 2pi)
    # tau≈10, mu≈10. Try x=11 → squared_err=1, surprise≈0.5*10*1 - 0.5*log(10/2pi)
    # ≈ 5 - 0.5*log(1.59) ≈ 5 - 0.23 ≈ 4.77 — too high. Try x=10.4: sq_err=0.16,
    # surprise ≈ 0.5*10*0.16 - 0.23 ≈ 0.8 - 0.23 ≈ 0.57 — too low (< log(2)≈0.69).
    # Try x=10.5: sq_err=0.25, surprise ≈ 1.25 - 0.23 ≈ 1.02 — middling. Good.
    surprise_check = b.surprise(10.5)
    assert math.log(2.0) < surprise_check < math.log(20.0), (
        f"test setup: surprise={surprise_check} not in middling band"
    )
    b.update(evidence_value=10.5, evidence_precision=1.0)
    assert b.n_confirmed == confirmed_before
    assert b.n_contradicted == contradicted_before


# ============================================================
# CategoricalBelief
# ============================================================


def test_categorical_mode_match_increments_confirmed():
    """Observing the current mode increments n_confirmed."""
    b = CategoricalBelief(name="lang", alphas={"en": 1.0, "fr": 1.0, "de": 1.0})
    for _ in range(10):
        b.update("en")
    n_before = b.n_confirmed
    b.update("en")
    assert b.n_confirmed == n_before + 1


def test_categorical_rare_increments_contradicted():
    """Observing a category below 1/(2N) probability increments n_contradicted."""
    # 4 categories, N=4 → threshold = 1/(2*4) = 0.125.
    # Build a belief where "en" dominates and "rare" is below 0.125.
    b = CategoricalBelief(
        name="lang",
        alphas={"en": 100.0, "fr": 1.0, "de": 1.0, "rare": 0.1},
    )
    for _ in range(5):
        b.update("en")  # bumps n_updates and n_confirmed
    n_contradicted_before = b.n_contradicted
    # P(rare) = ~0.1 / total << 0.125 → CONTRADICTING
    probs = b.probabilities()
    assert probs["rare"] < 1.0 / (2.0 * len(b.alphas))
    b.update("rare")
    assert b.n_contradicted == n_contradicted_before + 1


def test_categorical_mid_no_change():
    """Observing a non-mode, non-rare category leaves counters unchanged."""
    b = CategoricalBelief(
        name="lang",
        alphas={"en": 5.0, "fr": 3.0, "de": 1.0},
    )
    for _ in range(3):
        b.update("en")
    confirmed_before = b.n_confirmed
    contradicted_before = b.n_contradicted
    # P(fr) is between 1/(2*3)=0.167 and the mode → NEUTRAL
    probs = b.probabilities()
    assert probs["fr"] >= 1.0 / (2.0 * len(b.alphas))
    assert max(probs, key=probs.get) != "fr"
    b.update("fr")
    assert b.n_confirmed == confirmed_before
    assert b.n_contradicted == contradicted_before


# ============================================================
# OpenCategoricalBelief
# ============================================================


def test_open_cat_similar_text_increments_confirmed():
    """Text above 0.85 similarity to existing canonical increments n_confirmed."""
    b = OpenCategoricalBelief(name="role")
    # Seed with a canonical, then re-observe the same string → similarity 1.0
    for _ in range(5):
        b.update("software engineer")
    n_before = b.n_confirmed
    b.update("software engineer")
    assert b.n_confirmed == n_before + 1


def test_open_cat_novel_text_increments_contradicted():
    """Text spawning new canonical increments n_contradicted."""
    b = OpenCategoricalBelief(name="topic")
    for _ in range(5):
        b.update("python programming")
    n_before = b.n_contradicted
    # Wildly different topic → similarity below value_match_threshold
    # → spawns a new canonical → CONTRADICTING
    b.update("the chemical composition of granite rocks")
    assert b.n_contradicted == n_before + 1


def test_open_cat_borderline_no_change():
    """Borderline similarity (between value_match_threshold and 0.85) leaves counters unchanged.

    Constructing a clean borderline observation deterministically is hard
    with sentence-transformer embeddings, so we directly invoke the
    classifier with a synthesized similarity and verify the policy.
    """
    from brain.core.belief import MatchOutcome

    b = OpenCategoricalBelief(name="topic")
    for _ in range(3):
        b.update("python programming")
    # Direct classifier call — bypass embedding lookup. idx=0 (existing
    # canonical), similarity in the borderline band.
    outcome = b._pre_update_evaluate(idx=0, similarity=0.82)
    assert outcome == MatchOutcome.NEUTRAL


# ============================================================
# Reliability monotonicity from auto-counts
# ============================================================


def test_reliability_reflects_auto_counts():
    """After several auto-confirms, reliability() rises monotonically."""
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    # First update establishes the prior (NEUTRAL), subsequent confirms bump
    b.update(evidence_value=10.0, evidence_precision=1.0)
    rels = []
    for _ in range(5):
        b.update(evidence_value=10.0, evidence_precision=1.0)
        rels.append(b.reliability())
    # Strict monotonic non-decrease (each confirm pulls reliability up)
    for i in range(1, len(rels)):
        assert rels[i] >= rels[i - 1]
    assert rels[-1] > rels[0]


def test_repeated_confirms_increase_reliability():
    """Explicit monotonicity check across 10 confirms.

    First couple of updates may be NEUTRAL (prior still wide, surprise
    above the log(2) confirm cutoff). Once the belief tightens, every
    subsequent on-mean observation confirms. Asserts ≥ 8 confirms across
    10 updates plus a clear reliability gain.
    """
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    b.update(evidence_value=10.0, evidence_precision=1.0)  # establish prior
    initial_reliability = b.reliability()
    for _ in range(10):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    assert b.n_confirmed >= 8
    assert b.reliability() > initial_reliability


def test_first_update_of_fresh_belief_neutral():
    """First update on a brand-new belief is NEUTRAL.

    The pre-update state IS the prior; confirmation/contradiction is
    undefined. Holds across all three belief types.
    """
    # NIG-Gaussian
    b1 = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    b1.update(evidence_value=10.0, evidence_precision=1.0)
    assert b1.n_confirmed == 0
    assert b1.n_contradicted == 0

    # Categorical
    b2 = CategoricalBelief(name="y", alphas={"a": 1.0, "b": 1.0})
    b2.update("a")
    assert b2.n_confirmed == 0
    assert b2.n_contradicted == 0

    # OpenCategorical
    b3 = OpenCategoricalBelief(name="z")
    b3.update("anything")
    assert b3.n_confirmed == 0
    assert b3.n_contradicted == 0
