"""
The offline ``NormalKnownVariance`` and ``Poisson`` on both backends, against
references that share no formula with them.

The segment log marginals are the table ``P`` of
``offline_changepoint_detection``, so one call checks the likelihood of a
backend through the public function. The references are the chain rule of
``scipy.stats.norm`` and ``scipy.stats.nbinom`` one-step predictives and an
enumeration of all segmentations with those likelihoods. Exact arithmetic at
large offsets is in ``tests/test_offline_large_offsets.py``.
"""

import math

import numpy as np
import pytest
import torch
from scipy import stats

from bayesian_changepoint_detection import (
    offline_changepoint_detection,
    offline_changepoint_marginals,
)
from bayesian_changepoint_detection import offline_likelihoods as off
from tests.test_offline_zero_evidence import MASSES, _log_prior, brute_force_table

# (variance, mu0, prior_variance) and (alpha0, beta0). No parameter equals
# another or a round number, so a swapped argument cannot go unnoticed.
NORMAL_PRIOR = (0.7, -0.4, 2.5)
POISSON_PRIOR = (1.5, 0.4)


def normal_log_predictive(x, segment):
    """``ln p(x | segment)`` from ``scipy.stats.norm``, on the posterior of
    the mean after the whole segment in closed form (Murphy 2007, equations
    20, 24 and 36)."""
    variance, mu0, prior_variance = NORMAL_PRIOR
    posterior_variance = 1 / (1 / prior_variance + len(segment) / variance)
    mean = posterior_variance * (mu0 / prior_variance + np.sum(segment) / variance)
    scale = math.sqrt(posterior_variance + variance)
    return float(stats.norm.logpdf(x, loc=mean, scale=scale))


def poisson_log_predictive(x, segment):
    """``ln p(x | segment)`` from ``scipy.stats.nbinom``, on the Gamma
    posterior of the whole segment (Gelman et al. 2013, section 2.6)."""
    alpha0, beta0 = POISSON_PRIOR
    rate = beta0 + len(segment)
    return float(stats.nbinom.logpmf(x, alpha0 + np.sum(segment), rate / (rate + 1)))


def normal_series(n, seed):
    rng = np.random.default_rng(seed)
    half = n // 2
    return np.concatenate([rng.normal(0.3, 1.0, half), rng.normal(4.0, 0.5, n - half)])


def poisson_series(n, seed):
    # Counts of 0, and segment totals on both sides of 16, where the Rust
    # backend changes its formula for a difference of two lgamma values.
    rng = np.random.default_rng(seed)
    half = n // 2
    counts = np.concatenate([rng.poisson(0.7, half), rng.poisson(9.0, n - half)])
    return counts.astype(float)


# name -> (series, likelihood, one-step log predictive)
MODELS = {
    "normal": (
        normal_series,
        lambda: off.NormalKnownVariance(
            device="cpu",
            variance=NORMAL_PRIOR[0],
            mu0=NORMAL_PRIOR[1],
            prior_variance=NORMAL_PRIOR[2],
        ),
        normal_log_predictive,
    ),
    "poisson": (
        poisson_series,
        lambda: off.Poisson(
            device="cpu", alpha0=POISSON_PRIOR[0], beta0=POISSON_PRIOR[1]
        ),
        poisson_log_predictive,
    ),
}


def chain_rule(data, log_predictive):
    """``loglik[a, b]``, the log marginal likelihood of ``data[a:b]`` as the
    sum of the log predictive of each observation given the ones before."""
    loglik = {}
    for a in range(len(data)):
        total = 0.0
        for b in range(a + 1, len(data) + 1):
            total += log_predictive(data[b - 1], data[a : b - 1])
            loglik[a, b] = total
    return loglik


@pytest.mark.math
@pytest.mark.parametrize("model", MODELS)
def test_segment_marginals_match_the_scipy_chain_rule(model, backend):
    # Measured: 3e-14 for the Normal model and 2e-13 for the Poisson model,
    # on both backends.
    series, likelihood, log_predictive = MODELS[model]
    n = 28
    data = series(n, seed=3)
    _, P, _ = offline_changepoint_detection(
        data, _log_prior(MASSES["const"](n)), likelihood(), backend=backend
    )
    for (a, b), expected in chain_rule(data, log_predictive).items():
        assert abs(P[a, b - 1].item() - expected) < 1e-10, (a, b)


@pytest.mark.math
@pytest.mark.parametrize("prior_name", sorted(MASSES))
@pytest.mark.parametrize("model", MODELS)
def test_table_and_marginals_match_the_enumeration(model, prior_name, backend):
    # Measured: 1e-14 on both backends.
    series, likelihood, log_predictive = MODELS[model]
    n = 9
    data = series(n, seed=7)
    mass = MASSES[prior_name](n)
    table, evidence = brute_force_table(n, chain_rule(data, log_predictive), mass)

    Q, _, Pcp = offline_changepoint_detection(
        data, _log_prior(mass), likelihood(), backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, _log_prior(mass), likelihood(), backend=backend
    )

    assert abs(Q[0].item() - math.log(evidence)) < 1e-11
    np.testing.assert_allclose(Pcp.exp().numpy(), table, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.isneginf(Pcp.numpy()), table == 0)
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), table.sum(0), rtol=1e-9, atol=1e-12
    )


@pytest.mark.behavior
@pytest.mark.parametrize("model", MODELS)
def test_marginals_equal_the_column_sums_of_the_table(model, backend):
    series, likelihood, _ = MODELS[model]
    n = 120
    data = torch.as_tensor(series(n, seed=6))
    prior = _log_prior(MASSES["const"](n))
    _, _, Pcp = offline_changepoint_detection(
        data, prior, likelihood(), backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, prior, likelihood(), backend=backend
    )
    assert torch.allclose(log_marginals.exp(), Pcp.exp().sum(0), rtol=1e-9, atol=1e-13)
    assert int(log_marginals.argmax()) == n // 2 - 1
