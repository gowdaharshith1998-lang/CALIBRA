from __future__ import annotations

from collections import Counter

from brain.core.belief import Belief
from brain.core.bmr import BMRSweepResult, bmr_sweep
from brain.core.hierarchy import HierarchicalNetwork


def _nig_memory_belief(name: str, value: float) -> Belief:
    belief = Belief(name=name, mu=value, kappa=10.0, nu=10.0, sigma_sq=1.0)
    belief.update(value)
    return belief


def test_hierarchy_observe_runs_bmr_periodically(monkeypatch):
    """
    With 50 seeded beliefs, 60 observations should trigger at least five
    BMR sweeps.
    """
    net = HierarchicalNetwork()
    for i in range(50):
        net.add_memory(_nig_memory_belief(f"seed_{i}", float(i)))

    calls: list[int] = []

    def fake_bmr(_network):
        calls.append(1)
        return BMRSweepResult(0, 0, 0, 0, [])

    import brain.core.bmr

    monkeypatch.setattr(brain.core.bmr, "bmr_sweep", fake_bmr)

    for i in range(60):
        net.observe(hint=f"unique_hint_{i}", value=float(i))

    assert len(calls) >= 5


def test_hierarchy_observe_redundant_evidence_stays_compact():
    """
    Repeated evidence for the same fact should stay compact; 100 updates of a
    single numeric fact cannot create 100 surviving beliefs.
    """
    net = HierarchicalNetwork()

    for _ in range(100):
        net.observe(hint="user_age", value=31.0)

    assert len(net.network.beliefs) < 100


def test_bmr_sweep_preserves_union_of_evidence(monkeypatch):
    """
    When BMR merges beliefs, the merged beliefs must retain all evidence
    from the originals (no information is silently dropped).
    """
    net = HierarchicalNetwork()
    for i in range(3):
        net.add_memory(_nig_memory_belief(f"fact_{i}", float(i)))

    original = Counter()
    for belief in net.network.beliefs.values():
        original.update(belief.evidence_log)

    # Deterministic candidates avoid any embedding/ranking nondeterminism.
    def fixed_candidates(_network, **kwargs):
        return [("fact_0", "fact_1"), ("fact_0", "fact_2")]

    monkeypatch.setattr("brain.core.bmr._find_merge_candidates", fixed_candidates)
    result = bmr_sweep(net, seed=42)

    after = Counter()
    for belief in net.network.beliefs.values():
        after.update(belief.evidence_log)

    assert result.n_merges_applied >= 1
    assert after == original
    assert all(hasattr(b, "evidence_log") for b in net.network.beliefs.values())
