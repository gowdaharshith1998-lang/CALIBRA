import pytest

from brain.continual.online_beta import BetaPosterior, update, update_many
from brain.continual.feedback import record_outcome
from brain.core.network import BeliefNetwork
from brain.core.belief import Belief


def test_beta_update_confirmed_increments_alpha():
    prior = BetaPosterior(alpha=1.0, beta=1.0)
    post = update(prior, confirmed=True)
    assert post.alpha == 2.0
    assert post.beta == 1.0


def test_beta_update_contradicted_increments_beta():
    prior = BetaPosterior(alpha=1.0, beta=1.0)
    post = update(prior, confirmed=False)
    assert post.alpha == 1.0
    assert post.beta == 2.0


def test_beta_mean_after_50_50_mix_approaches_half():
    post = update_many(BetaPosterior(1.0, 1.0), n_confirmed=50, n_contradicted=50)
    assert post.mean == pytest.approx(0.5, abs=1e-9)


def test_beta_variance_decreases_with_observations():
    prior = BetaPosterior(1.0, 1.0)
    post = update_many(prior, n_confirmed=20, n_contradicted=20)
    assert post.variance < prior.variance


def test_record_outcome_updates_belief_reliability_counts():
    net = BeliefNetwork()
    b = Belief("x", mu=0.0, tau=1.0)
    net.add_belief(b)

    record_outcome(net, "x", confirmed=True)
    record_outcome(net, "x", confirmed=False)

    assert b.n_confirmed == 1
    assert b.n_contradicted == 1
    assert b.reliability() == pytest.approx(0.5)


def test_record_outcome_handles_unknown_belief_id():
    net = BeliefNetwork()
    with pytest.raises(KeyError):
        record_outcome(net, "missing", confirmed=True)


def test_update_many_equivalent_to_repeated_singles():
    prior = BetaPosterior(1.0, 1.0)
    a = update_many(prior, n_confirmed=3, n_contradicted=2)

    b = prior
    for _ in range(3):
        b = update(b, confirmed=True)
    for _ in range(2):
        b = update(b, confirmed=False)

    assert a == b


def test_continual_module_imports_cleanly():
    import brain.continual as continual

    assert continual.BetaPosterior is BetaPosterior

