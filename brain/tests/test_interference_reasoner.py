import math

import pytest

from brain.core.open_categorical import OpenCategoricalBelief
from brain.curiosity.interference_reasoner import (
    Hypothesis,
    detect_contention,
    interference_reason,
    modulated_eig,
)
from brain.quantum.phase_belief.belief import PhaseEncodedBelief
from brain.quantum.phase_belief.interference import InterferenceMode


def _belief_with_counts(name: str, counts: dict[str, float]) -> OpenCategoricalBelief:
    """
    Build an OpenCategoricalBelief without invoking sentence-transformers.
    Tests only need probabilities(), which reads canonicals' counts.
    """
    b = OpenCategoricalBelief(name=name)
    b.canonicals = []
    for k, v in counts.items():
        b.canonicals.append(
            {
                "canonical_text": k,
                "count": float(v),
                "embedding": None,
                "aliases": [],
            }
        )
    b.n_updates = 10
    return b


def test_detect_contention_returns_none_when_dominant_winner():
    b = _belief_with_counts("job", {"a": 10, "b": 1, "c": 1})
    assert detect_contention(b, threshold=0.15) is None


def test_detect_contention_returns_top2_when_close():
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})
    assert detect_contention(b, threshold=0.15) == ["a", "b"]


def test_detect_contention_threshold_tunable():
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})
    assert detect_contention(b, threshold=0.05) is None
    assert detect_contention(b, threshold=0.20) == ["a", "b"]


def test_interference_reason_returns_none_on_no_contention():
    b = _belief_with_counts("job", {"a": 10, "b": 1})
    assert interference_reason(b, time_s=1.0, context="ctx") is None


def test_default_modulation_is_no_modulation(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})
    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )

    r_default = interference_reason(b, time_s=1.0, context="ctx")
    r_nomod = interference_reason(b, time_s=1.0, context="ctx", modulation="no_modulation")

    assert r_default is not None and r_nomod is not None
    assert r_default.weighted_eig == pytest.approx(r_nomod.weighted_eig)


def test_interference_reason_constructive_high_confidence(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})

    # Force aligned phases → constructive.
    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)

    r = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r is not None
    assert r.interference_mode == InterferenceMode.constructive
    assert 0.5 <= r.confidence <= 1.0
    assert isinstance(r.recommended_question, str) and r.recommended_question


def test_interference_reason_destructive_low_confidence(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})

    # Force opposed phases: label 'a' at 0, label 'b' at pi.
    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else math.pi

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)

    r = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r is not None
    assert r.interference_mode == InterferenceMode.destructive
    assert 0.0 <= r.confidence <= 1.0


def test_interference_reason_orthogonal_neutral(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})

    # Force orthogonal phases: 0 and pi/2.
    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else (math.pi / 2.0)

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)

    r = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r is not None
    assert r.interference_mode == InterferenceMode.orthogonal


def test_weighted_eig_higher_under_constructive(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})

    # Constructive.
    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )
    r1 = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r1 is not None

    # Neutral (neither): put phases outside any window (e.g., delta ~ 0.6 rad).
    def fake_derive_phase2(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else 0.6

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase2)
    r2 = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r2 is not None

    assert r1.weighted_eig >= r2.weighted_eig


def test_weighted_eig_lower_under_destructive(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})

    # Destructive.
    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else math.pi

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)
    r1 = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r1 is not None

    # Neutral.
    def fake_derive_phase2(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else 0.6

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase2)
    r2 = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r2 is not None

    assert r1.weighted_eig <= r2.weighted_eig


def test_recommended_question_uses_top_hypothesis_label(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})
    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )
    r = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r is not None
    assert "'job'" in r.recommended_question
    assert ("'a'" in r.recommended_question) or ("'b'" in r.recommended_question)


def test_phase_derivation_called_deterministically(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})
    calls: list[str] = []

    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        calls.append(context)
        return 0.0

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)
    _ = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert calls == ["ctx|job|a", "ctx|job|b"]


def test_returns_hypothesis_per_contender(monkeypatch):
    b = _belief_with_counts("job", {"a": 5, "b": 4, "c": 1})
    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )
    r = interference_reason(b, time_s=1.0, context="ctx", modulation="real_interference")
    assert r is not None
    assert len(r.hypotheses) == 2
    assert {h.label for h in r.hypotheses} == {"a", "b"}


def test_modulated_eig_uses_quantum_overlap_formula():
    h_a = Hypothesis(
        label="a",
        amplitude=PhaseEncodedBelief.from_polar(1.0, 0.0).amplitude,
        classical_weight=0.7,
        eig=1.0,
    )
    h_b = Hypothesis(
        label="b",
        amplitude=PhaseEncodedBelief.from_polar(1.0, math.pi).amplitude,
        classical_weight=0.6,
        eig=1.0,
    )

    weighted, details = modulated_eig(h_a, h_b, "q", base_eig=1.0, modulation="real_interference")
    assert math.isclose(weighted, 0.0, abs_tol=1e-12)
    overlap = details["overlap"]
    factor = abs(1 + overlap) ** 2 / 2
    assert weighted == pytest.approx(factor * 1.0)


def test_modulated_eig_random_mode_is_stochastic_around_expected_range():
    h_a = Hypothesis(
        label="a",
        amplitude=PhaseEncodedBelief.from_polar(1.0, 0.0).amplitude,
        classical_weight=0.7,
        eig=1.0,
    )
    h_b = Hypothesis(
        label="b",
        amplitude=PhaseEncodedBelief.from_polar(1.0, 0.25).amplitude,
        classical_weight=0.6,
        eig=1.0,
    )

    values = [
        modulated_eig(h_a, h_b, "q", base_eig=2.0, modulation="random_factor")[0] for _ in range(8)
    ]
    assert all(0.5 <= (v / 2.0) <= 1.5 for v in values)
    assert len({round(v, 12) for v in values}) >= 2


def test_modulated_eig_no_modulation_keeps_value():
    h_a = Hypothesis(
        label="a",
        amplitude=PhaseEncodedBelief.from_polar(1.0, 0.0).amplitude,
        classical_weight=0.7,
        eig=0.55,
    )
    h_b = Hypothesis(
        label="b",
        amplitude=PhaseEncodedBelief.from_polar(1.0, 1.3).amplitude,
        classical_weight=0.6,
        eig=0.45,
    )
    weighted, _ = modulated_eig(h_a, h_b, "q", base_eig=2.5, modulation="no_modulation")
    assert weighted == pytest.approx(2.5)
