"""
Counterfactual reasoning — "what would happen if?"

Pure functions over belief copies. NEVER mutates the input belief.
This is the core math behind expected information gain, which powers
the curiosity engine (Week 3-4).

Three primitives:
  - counterfactual_update(belief, value, weight) -> new belief
  - kl_divergence(prior_belief, posterior_belief) -> scalar
  - expected_information_gain(belief, possible_values, weight) -> scalar

Math reference: Standard variational Bayes. KL divergence formulas:
  - Gaussian (univariate, same form):
      KL = 0.5 * (tau_q/tau_p + tau_p*(mu_p - mu_q)^2 - 1 - log(tau_q/tau_p))
  - Dirichlet (categorical):
      KL = sum_i [(alpha_q[i] - alpha_p[i]) * (digamma(alpha_q[i]) - digamma(alpha_q_total))
                  - log(gamma(alpha_q[i])/gamma(alpha_p[i]))]
           + log(gamma(alpha_q_total)/gamma(alpha_p_total))
"""

from __future__ import annotations
import math
import copy
from typing import Union

from brain.core.belief import Belief, EPSILON
from brain.core.categorical_belief import CategoricalBelief, ALPHA_FLOOR


# Numerical safety floor for KL divergence — KL can spike near zero.
KL_EPSILON = 1e-12


def counterfactual_update(belief, value, weight: float = 1.0):
    """
    Return a NEW belief representing what `belief` would look like
    after applying the hypothetical evidence (value, weight).
    
    Does NOT mutate the input belief.
    
    For Belief: value is float, weight is precision.
    For CategoricalBelief: value is str (category), weight is evidence weight.
    """
    if weight < 0:
        raise ValueError(f"Weight must be >= 0, got {weight}")
    
    # Deep copy so we don't accidentally share state
    new_belief = copy.deepcopy(belief)
    
    if isinstance(new_belief, Belief):
        # Bayesian update on the COPY
        new_tau = new_belief.tau + weight
        new_mu = (new_belief.tau * new_belief.mu + weight * float(value)) / new_tau
        new_belief.mu = new_mu
        new_belief.tau = new_tau
        new_belief.n_updates += 1
        return new_belief
    
    elif isinstance(new_belief, CategoricalBelief):
        # Same logic as CategoricalBelief.update but on copy
        if str(value) not in new_belief.alphas:
            from brain.core.categorical_belief import DEFAULT_PRIOR_ALPHA
            new_belief.alphas[str(value)] = DEFAULT_PRIOR_ALPHA
        new_belief.alphas[str(value)] += weight
        new_belief.n_updates += 1
        return new_belief
    
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")


def kl_divergence_gaussian(p: Belief, q: Belief) -> float:
    """
    KL divergence KL(q || p) for two univariate Gaussians.
    
    Conceptually: how surprising is q's distribution if we expected p?
    
    Formula for KL(N(mu_q, 1/tau_q) || N(mu_p, 1/tau_p)):
        KL = 0.5 * [tau_p/tau_q + tau_p*(mu_p - mu_q)^2 - 1 - log(tau_p/tau_q)]
    
    Wait — let me be careful with notation. Standard formula:
        KL(q || p) where q ~ N(mu_q, sigma_q^2), p ~ N(mu_p, sigma_p^2):
        
        KL = log(sigma_p/sigma_q) + (sigma_q^2 + (mu_q - mu_p)^2) / (2*sigma_p^2) - 0.5
    
    Converting to precision (tau = 1/sigma^2):
        sigma_q^2 = 1/tau_q, sigma_p^2 = 1/tau_p
        log(sigma_p/sigma_q) = 0.5 * log(tau_q/tau_p)
        (sigma_q^2 + (mu_q-mu_p)^2) / (2*sigma_p^2) = tau_p/(2*tau_q) + tau_p*(mu_q-mu_p)^2 / 2
        
    KL(q||p) = 0.5*log(tau_q/tau_p) + tau_p/(2*tau_q) + tau_p*(mu_q-mu_p)^2/2 - 0.5
    """
    if p.tau < KL_EPSILON or q.tau < KL_EPSILON:
        # Either distribution is essentially uniform — KL undefined
        return 0.0
    
    log_term = 0.5 * math.log(q.tau / p.tau)
    trace_term = p.tau / (2.0 * q.tau)
    mean_term = p.tau * (q.mu - p.mu) ** 2 / 2.0
    
    kl = log_term + trace_term + mean_term - 0.5
    
    # KL should be >= 0 in theory; numerical issues might give small negatives
    return max(0.0, kl)


def kl_divergence_categorical(p: CategoricalBelief, q: CategoricalBelief) -> float:
    """
    KL divergence KL(q_dist || p_dist) for two categorical distributions
    derived from Dirichlet beliefs.
    
    Uses the expected categorical distributions (alpha[i] / total_alpha),
    NOT the full Dirichlet KL — simpler, sufficient for our purposes.
    
    KL(q || p) = sum_i q[i] * log(q[i] / p[i])
    
    Categories present in q but not p contribute infinity in theory; we
    floor with KL_EPSILON to keep things finite.
    """
    p_probs = p.probabilities()
    q_probs = q.probabilities()
    
    if not q_probs:
        return 0.0
    
    kl = 0.0
    for cat, q_prob in q_probs.items():
        if q_prob < KL_EPSILON:
            continue
        p_prob = p_probs.get(cat, KL_EPSILON)
        if p_prob < KL_EPSILON:
            p_prob = KL_EPSILON
        kl += q_prob * math.log(q_prob / p_prob)
    
    return max(0.0, kl)


def kl_divergence(prior, posterior) -> float:
    """
    KL divergence KL(posterior || prior). Dispatches by belief type.
    
    Higher = posterior is more different from prior = more learning happened.
    Zero = posterior identical to prior = no information gained.
    """
    if isinstance(prior, Belief) and isinstance(posterior, Belief):
        return kl_divergence_gaussian(prior, posterior)
    elif isinstance(prior, CategoricalBelief) and isinstance(posterior, CategoricalBelief):
        return kl_divergence_categorical(prior, posterior)
    else:
        raise TypeError(
            f"Mismatched or unknown belief types: "
            f"{type(prior).__name__}, {type(posterior).__name__}"
        )


def expected_information_gain(
    belief,
    possible_values: list,
    weight: float = 1.0,
) -> float:
    """
    Compute expected KL divergence over all possible answers to a question.
    
    For each candidate value v:
      - Counterfactually update belief with (v, weight)
      - Compute KL(updated_belief || current_belief)
      - Weight by probability of seeing v under current belief
    
    Sum gives expected information gain. Higher = asking this question
    would teach the brain more on average.
    
    For Gaussian beliefs: possible_values is a list of floats (sample points).
    For Categorical: possible_values is a list of category strings.
    
    NOTE: For Gaussians, this is sample-based, not analytic — caller picks
    the sample points. A reasonable choice is values within mu ± 2*sigma.
    """
    if not possible_values:
        return 0.0
    
    if weight < 0:
        raise ValueError(f"weight must be >= 0, got {weight}")
    
    if isinstance(belief, Belief):
        # For each candidate value, compute its likelihood under current belief
        # and the KL divergence after a counterfactual update.
        total_likelihood = 0.0
        weighted_kl = 0.0
        
        for v in possible_values:
            # Likelihood = N(v | mu, 1/tau)
            if belief.tau < KL_EPSILON:
                likelihood = 1.0  # uniform — all values equally likely
            else:
                error = float(v) - belief.mu
                likelihood = math.exp(-0.5 * belief.tau * error ** 2)
            
            updated = counterfactual_update(belief, v, weight)
            kl = kl_divergence_gaussian(belief, updated)
            
            total_likelihood += likelihood
            weighted_kl += likelihood * kl
        
        if total_likelihood < KL_EPSILON:
            return 0.0
        return weighted_kl / total_likelihood
    
    elif isinstance(belief, CategoricalBelief):
        # For categorical, likelihood of seeing category c = current p(c)
        probs = belief.probabilities()
        total_eig = 0.0
        
        for v in possible_values:
            cat = str(v)
            # Likelihood of this category under current belief
            # If never seen, treat as low-probability event
            p_v = probs.get(cat, KL_EPSILON)
            
            updated = counterfactual_update(belief, v, weight)
            kl = kl_divergence_categorical(belief, updated)
            
            total_eig += p_v * kl
        
        return total_eig
    
    else:
        raise TypeError(f"Unknown belief type: {type(belief).__name__}")
