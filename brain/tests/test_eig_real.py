"""Tests for the real expected-information-gain implementation."""

from __future__ import annotations

from brain.curiosity import EIGResult
from brain.core.belief import Belief
from brain.curiosity import eig


def _belief_with_gaussian(tau: float = 0.2, mu: float = 1.0) -> Belief:
    b = Belief(name="x", mu=mu, tau=tau, prior_tau=tau, prior_mu=mu)
    return b


def test_compute_eig_is_non_negative():
    b = _belief_with_gaussian(tau=0.1, mu=2.0)
    out = eig.compute("what is x?", b, n_samples=8)
    assert isinstance(out, EIGResult)
    assert out.value >= 0.0


def test_known_answer_yields_zero_gain_with_deterministic_update():
    # Degenerate categorical belief: one category has all mass.
    # Any sampled known answer keeps entropy at zero => zero EIG.
    from brain.core.categorical_belief import CategoricalBelief

    b = CategoricalBelief(name="only")
    b.alphas = {"A": 10.0}
    b.n_updates = 10

    out = eig.compute("what is it?", b, n_samples=4)
    assert out.prior_entropy == 0.0
    assert out.value == 0.0


def test_split_posterior_distribution_gives_higher_eig(monkeypatch):
    """
    When answer sampling branches between alternatives, expected posterior
    entropy should not be worse than the deterministic no-shift baseline.
    """
    class ToyBelief:
        def __init__(self, entropy: float):
            self._entropy = entropy

        def entropy(self):
            return self._entropy

        def __deepcopy__(self, memo):
            return ToyBelief(self._entropy)

        def update(self, value, evidence_weight: float = 1.0):
            if str(value) == "shift":
                self._entropy = max(0.0, self._entropy - 0.6)
            elif str(value) == "no_shift":
                self._entropy = max(0.0, self._entropy - 0.1)
            return 0.0

    t = ToyBelief(1.5)

    # Deterministic no-shift path: always no-shift.
    monkeypatch.setattr(eig, "sample_answers", lambda question, belief, n=32: ["no_shift"] * int(n))
    deterministic = eig.compute("q", t, n_samples=6)

    # Split path: half no-shift, half shift.
    monkeypatch.setattr(
        eig,
        "sample_answers",
        lambda question, belief, n=32: ["shift" if i % 2 else "no_shift" for i in range(int(n))],
    )
    split = eig.compute("q", t, n_samples=6)

    assert split.value >= deterministic.value
    assert split.value > 0.0
    assert split.n_samples == 6
