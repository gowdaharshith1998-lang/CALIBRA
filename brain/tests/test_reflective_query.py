import math
import os
import tempfile
import types

import pytest

from brain.core.calibration import CalibrationResult, KnowledgeState
from brain.core.network import BeliefNetwork
from brain.core.open_categorical import OpenCategoricalBelief
from brain.metacognition.meta_store import MetaStore
from brain.metacognition.reflective import reflective_query


def _open_cat_counts(name: str, counts: dict[str, float]) -> OpenCategoricalBelief:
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


def test_reflective_query_returns_all_three_layers():
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.base.state in (KnowledgeState.KNOW, KnowledgeState.UNCERTAIN, KnowledgeState.UNKNOWN)
    assert r.meta.target == "job"
    assert r.interference is not None


def test_reflective_falls_back_to_meta_when_no_contention(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 10, "b": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    calls = {"n": 0}

    def boom(*args, **kwargs):
        calls["n"] += 1
        raise AssertionError("interference_reason should not run without contention")

    monkeypatch.setattr("brain.metacognition.reflective.interference_reason", boom)

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert calls["n"] == 0
    assert r.interference is None
    assert r.reflective_confidence == pytest.approx(r.meta.meta_confidence)


def test_reflective_amplifies_under_constructive_interference(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.interference is not None
    assert r.reflective_confidence == pytest.approx(min(1.0, r.meta.meta_confidence * 1.10))


def test_reflective_dampens_under_destructive_interference(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else math.pi

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.interference is not None
    assert r.reflective_confidence == pytest.approx(r.meta.meta_confidence * 0.50)


def test_reflective_neutral_under_orthogonal_interference(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else (math.pi / 2.0)

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.interference is not None
    assert r.reflective_confidence == pytest.approx(r.meta.meta_confidence)


def test_reflective_state_unknown_when_meta_unknown():
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.meta.meta_state == "UNKNOWN"
    assert r.reflective_state == "UNKNOWN"


def test_reflective_state_unknown_when_destructive_pushes_below_threshold(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    # Seed meta track long enough to escape UNKNOWN, with middling reliability so meta_state becomes UNCERTAIN.
    import time as _time

    from brain.metacognition.meta_belief import MetaBelief, MetaPredictionRecord

    mb = MetaBelief(target_belief_id="job")
    t = _time.time()
    for i in range(3):
        mb.append(
            MetaPredictionRecord(timestamp=t + i, state="KNOW", confidence=0.9, outcome="confirmed")
        )
    for i in range(3, 6):
        mb.append(
            MetaPredictionRecord(
                timestamp=t + i, state="KNOW", confidence=0.9, outcome="contradicted"
            )
        )
    store.upsert(mb)

    def fake_derive_phase(time_s, context, *, salt="calibra.phase_belief"):
        return 0.0 if context.endswith("|a") else math.pi

    monkeypatch.setattr("brain.curiosity.interference_reasoner.derive_phase", fake_derive_phase)

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.meta.meta_state == "UNCERTAIN"
    assert r.reflective_confidence < 0.25
    assert r.reflective_state == "UNKNOWN"


def test_reflective_state_know_only_when_all_three_layers_agree(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    import time as _time

    from brain.metacognition.meta_belief import MetaBelief, MetaPredictionRecord

    mb = MetaBelief(target_belief_id="job")
    t = _time.time()
    for i in range(6):
        mb.append(
            MetaPredictionRecord(timestamp=t + i, state="KNOW", confidence=0.9, outcome="confirmed")
        )
    store.upsert(mb)

    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.base.state == KnowledgeState.KNOW
    assert r.meta.meta_state == "KNOW"
    assert r.interference is not None
    assert r.interference.interference_mode.value == "constructive"
    assert r.reflective_state == "KNOW"


def test_reasoning_string_describes_each_layer():
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    net.metacognition_store = MetaStore(path)  # type: ignore[attr-defined]

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert "Base:" in r.reasoning
    assert "Meta:" in r.reasoning
    assert "Interference:" in r.reasoning
    assert "Reflective:" in r.reasoning


def test_confidence_capped_at_1(monkeypatch):
    net = BeliefNetwork()
    b = _open_cat_counts("job", {"a": 5, "b": 4, "c": 1})
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    import time as _time

    from brain.metacognition.meta_belief import MetaBelief, MetaPredictionRecord

    mb = MetaBelief(target_belief_id="job")
    t = _time.time()
    for i in range(6):
        mb.append(
            MetaPredictionRecord(timestamp=t + i, state="KNOW", confidence=0.9, outcome="confirmed")
        )
    store.upsert(mb)

    fake_base = CalibrationResult(
        state=KnowledgeState.KNOW,
        confidence=0.99,
        surprise=float("nan"),
        free_energy=0.0,
        reasoning="fake",
    )

    monkeypatch.setattr(
        "brain.metacognition.reflective.meta_query",
        lambda *args, **kwargs: types.SimpleNamespace(
            meta_confidence=0.99,
            meta_state="KNOW",
            meta_reliability=1.0,
        ),
    )

    monkeypatch.setattr(
        "brain.metacognition.reflective.calibrated_query", lambda *args, **kwargs: fake_base
    )

    monkeypatch.setattr(
        "brain.curiosity.interference_reasoner.derive_phase", lambda *args, **kwargs: 0.0
    )

    r = reflective_query(net, "job", time_s=1.0, context="ctx")
    assert r.reflective_confidence <= 1.0 + 1e-9
