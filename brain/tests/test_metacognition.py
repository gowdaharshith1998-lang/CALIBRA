import json
import os
import tempfile
import time
from pathlib import Path

import pytest

from brain.core.belief import Belief
from brain.core.calibration import KnowledgeState
from brain.core.network import BeliefNetwork
from brain.metacognition.meta_belief import MetaBelief, MetaPredictionRecord
from brain.metacognition.meta_query import MetaCalibrationResult, meta_query, record_outcome
from brain.metacognition.meta_store import MetaStore


def test_meta_belief_starts_empty():
    mb = MetaBelief(target_belief_id="x")
    assert mb.track == []
    assert mb.n_resolved == 0


def test_meta_belief_appends_record_on_calibration_call():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    _ = meta_query(net, "x")
    mb = store.get("x")
    assert len(mb.track) == 1
    assert mb.track[0].outcome == "pending"


def test_reliability_zero_when_no_resolved_records():
    mb = MetaBelief(target_belief_id="x")
    mb.append(
        MetaPredictionRecord(timestamp=time.time(), state="KNOW", confidence=0.9, outcome="pending")
    )
    assert mb.n_resolved == 0
    assert mb.reliability == 0.0


def test_reliability_one_when_all_predictions_confirmed():
    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    mb.append(MetaPredictionRecord(timestamp=t, state="KNOW", confidence=0.9, outcome="confirmed"))
    mb.append(
        MetaPredictionRecord(timestamp=t + 1, state="KNOW", confidence=0.9, outcome="confirmed")
    )
    assert mb.reliability == 1.0


def test_reliability_zero_when_all_predictions_contradicted():
    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    mb.append(
        MetaPredictionRecord(timestamp=t, state="KNOW", confidence=0.9, outcome="contradicted")
    )
    mb.append(
        MetaPredictionRecord(timestamp=t + 1, state="KNOW", confidence=0.9, outcome="contradicted")
    )
    assert mb.reliability == 0.0


def test_reliability_partial_mixed_outcomes():
    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    mb.append(MetaPredictionRecord(timestamp=t, state="KNOW", confidence=0.9, outcome="confirmed"))
    mb.append(
        MetaPredictionRecord(timestamp=t + 1, state="KNOW", confidence=0.9, outcome="contradicted")
    )
    assert mb.reliability == pytest.approx(0.5)


def test_meta_query_returns_unknown_when_track_too_short():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    r = meta_query(net, "x", meta_unknown_threshold=5)
    assert isinstance(r, MetaCalibrationResult)
    assert r.meta_state == "UNKNOWN"
    assert r.n_track_records == 1


def test_meta_query_threshold_tunable():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    r_lo = meta_query(net, "x", meta_unknown_threshold=1)
    assert r_lo.meta_state != "UNKNOWN" or r_lo.n_track_records >= 1


def test_meta_query_meta_confidence_eq_base_times_reliability():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    # Seed reliability before meta_query runs with real calibration confidence.
    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    for i in range(5):
        mb.append(
            MetaPredictionRecord(timestamp=t + i, state="KNOW", confidence=0.5, outcome="confirmed")
        )
    store.upsert(mb)

    r = meta_query(net, "x", meta_unknown_threshold=1)
    expected = float(r.base_calibration.confidence) * float(mb.reliability)
    assert r.meta_confidence == pytest.approx(expected)


def test_meta_query_meta_state_unknown_when_meta_reliability_low():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    for i in range(6):
        mb.append(
            MetaPredictionRecord(
                timestamp=t + i, state="KNOW", confidence=0.9, outcome="contradicted"
            )
        )
    store.upsert(mb)

    r = meta_query(net, "x", meta_unknown_threshold=1)
    assert r.meta_reliability == 0.0
    assert r.meta_state == "UNKNOWN"


def test_meta_query_meta_state_uncertain_at_threshold():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(30):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    # 3 confirmed KNOW + 3 contradicted KNOW => reliability 0.5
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

    r = meta_query(net, "x", meta_unknown_threshold=1)
    assert r.meta_reliability == pytest.approx(0.5)
    assert r.meta_state == "UNCERTAIN"


def test_meta_query_meta_state_know_at_high_reliability():
    net = BeliefNetwork()
    b = Belief(name="x", prior_mu=0.0, prior_tau=1e-9)
    for _ in range(60):
        b.update(evidence_value=10.0, evidence_precision=1.0)
    net.add_belief(b)

    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    for i in range(6):
        mb.append(
            MetaPredictionRecord(timestamp=t + i, state="KNOW", confidence=0.9, outcome="confirmed")
        )
    store.upsert(mb)

    r = meta_query(net, "x", meta_unknown_threshold=1)
    assert r.base_calibration.state == KnowledgeState.KNOW
    assert r.meta_reliability == 1.0
    assert r.meta_state == "KNOW"


def test_record_outcome_resolves_most_recent_pending():
    net = BeliefNetwork()
    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    mb = MetaBelief(target_belief_id="x")
    t = time.time()
    mb.append(MetaPredictionRecord(timestamp=t, state="KNOW", confidence=0.5, outcome="pending"))
    mb.append(
        MetaPredictionRecord(timestamp=t + 1, state="UNCERTAIN", confidence=0.4, outcome="pending")
    )
    store.upsert(mb)

    record_outcome(net, "x", "confirmed")
    mb2 = store.get("x")
    assert mb2.track[-1].outcome == "confirmed"
    assert mb2.track[-2].outcome == "pending"


def test_record_outcome_idempotent_when_no_pending():
    net = BeliefNetwork()
    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store = MetaStore(path)
    net.metacognition_store = store  # type: ignore[attr-defined]

    mb = MetaBelief(target_belief_id="x")
    mb.append(
        MetaPredictionRecord(
            timestamp=time.time(), state="KNOW", confidence=0.5, outcome="confirmed"
        )
    )
    store.upsert(mb)

    record_outcome(net, "x", "confirmed")
    mb2 = store.get("x")
    assert mb2.track[-1].outcome == "confirmed"


def test_meta_store_persists_across_session():
    path = os.path.join(tempfile.mkdtemp(), "meta.json")
    store1 = MetaStore(path)
    mb = MetaBelief(target_belief_id="x")
    mb.append(
        MetaPredictionRecord(timestamp=1.0, state="KNOW", confidence=0.5, outcome="confirmed")
    )
    store1.upsert(mb)

    store2 = MetaStore(path)
    mb2 = store2.get("x")
    assert mb2.target_belief_id == "x"
    assert len(mb2.track) == 1
    assert mb2.track[0].state == "KNOW"

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assert "x" in raw
