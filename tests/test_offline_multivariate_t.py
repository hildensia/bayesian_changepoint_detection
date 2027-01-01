"""
The offline ``MultivariateT`` on both backends, against references that
share no formula with it.

The segment log marginals are the table ``P`` of
``offline_changepoint_detection``, so one call checks the likelihood of a
backend through the public function. The references are the chain rule of
``scipy.stats.multivariate_t`` one-step predictives and an enumeration of
all segmentations with those likelihoods. Exact rational arithmetic at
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

# dof0, kappa0, mu0 and Psi0. No parameter equals another or a round number,
# and the matrix is not diagonal, so a swapped argument cannot go unnoticed.
PRIOR = (
    4.7,
    2.5,
    np.array([-0.4, 0.3, 1.1]),
    np.array([[1.9, 0.4, -0.3], [0.4, 0.8, 0.2], [-0.3, 0.2, 1.3]]),
)


def likelihood(dims):
    dof0, kappa0, mu0, psi0 = PRIOR
    return off.MultivariateT(
        dof0=dof0,
        kappa0=kappa0,
        mu0=torch.as_tensor(mu0[:dims]),
        Psi0=torch.as_tensor(psi0[:dims, :dims]),
        device="cpu",
    )


def series(n, dims, seed):
    rng = np.random.default_rng(seed)
    mixing = np.eye(dims) + 0.4 * rng.standard_normal((dims, dims))
    data = rng.standard_normal((n, dims)) @ mixing.T
    data[n // 2 :] += 3.0
    return data


def log_predictive(x, segment):
    """``ln p(x | segment)`` from ``scipy.stats.multivariate_t``, on the
    Normal-Wishart posterior of the whole segment in closed form (Murphy
    2007, equations 251 to 254 and 258)."""
    dof, kappa, mu, psi = PRIOR
    n, dims = segment.shape
    mu, psi = mu[:dims], psi[:dims, :dims]
    if n:
        mean = segment.mean(axis=0)
        centered = segment - mean
        psi = (
            psi
            + centered.T @ centered
            + kappa * n / (kappa + n) * np.outer(mean - mu, mean - mu)
        )
        mu = (kappa * mu + n * mean) / (kappa + n)
        kappa, dof = kappa + n, dof + n
    df = dof - dims + 1
    shape = psi * (kappa + 1) / (kappa * df)
    return float(stats.multivariate_t.logpdf(x, loc=mu, shape=shape, df=df))


def chain_rule(data):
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
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_segment_marginals_match_the_scipy_chain_rule(dims, backend):
    # Measured: 2e-13 on both backends.
    n = 14
    data = series(n, dims, seed=dims)
    _, P, _ = offline_changepoint_detection(
        data, _log_prior(MASSES["const"](n)), likelihood(dims), backend=backend
    )
    for (a, b), expected in chain_rule(data).items():
        assert abs(P[a, b - 1].item() - expected) < 1e-10, (a, b)


@pytest.mark.math
@pytest.mark.parametrize("prior_name", sorted(MASSES))
def test_table_and_marginals_match_the_enumeration(prior_name, backend):
    # Measured: 8e-15 on both backends.
    n = 9
    data = series(n, 2, seed=7)
    mass = MASSES[prior_name](n)
    table, evidence = brute_force_table(n, chain_rule(data), mass)

    Q, _, Pcp = offline_changepoint_detection(
        data, _log_prior(mass), likelihood(2), backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, _log_prior(mass), likelihood(2), backend=backend
    )

    assert abs(Q[0].item() - math.log(evidence)) < 1e-11
    np.testing.assert_allclose(Pcp.exp().numpy(), table, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.isneginf(Pcp.numpy()), table == 0)
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), table.sum(0), rtol=1e-9, atol=1e-12
    )


@pytest.mark.behavior
def test_marginals_equal_the_column_sums_of_the_table(backend):
    n = 120
    data = torch.as_tensor(series(n, 4, seed=5))
    prior = _log_prior(MASSES["const"](n))
    model = off.MultivariateT(device="cpu")
    _, _, Pcp = offline_changepoint_detection(data, prior, model, backend=backend)
    log_marginals = offline_changepoint_marginals(data, prior, model, backend=backend)
    assert torch.allclose(log_marginals.exp(), Pcp.exp().sum(0), rtol=1e-9, atol=1e-13)
    assert int(log_marginals.argmax()) == n // 2 - 1


@pytest.mark.behavior
def test_a_psi0_that_is_not_positive_definite_is_rejected():
    # Up to 1.3.1 the class returned a number without meaning here.
    data = torch.randn(10, 2, dtype=torch.float64)
    indefinite = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    for psi0 in (indefinite, torch.zeros(2, 2)):
        model = off.MultivariateT(Psi0=psi0)
        with pytest.raises(ValueError, match="Psi0 must be symmetric and positive"):
            model.pdf_rows(data, 0)
        with pytest.raises(ValueError, match="Psi0 must be symmetric and positive"):
            model.pdf(data, 0, 5)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "model",
    [
        off.StudentT,
        off.NormalKnownVariance,
        off.MultivariateT,
        off.IndependentFeaturesLikelihood,
        off.FullCovarianceLikelihood,
    ],
)
def test_a_segment_that_ends_past_the_data_is_rejected(model):
    data = torch.randn(10, 2, dtype=torch.float64)
    with pytest.raises(ValueError, match="past the 10 observations"):
        model().pdf(data, 2, 15)
