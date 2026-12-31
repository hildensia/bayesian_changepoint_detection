"""
The offline ``IndependentFeaturesLikelihood`` and ``FullCovarianceLikelihood``
on both backends, against references that share no formula with them.

Both classes are zero-mean models of Xuan and Murphy (2007) whose prior scale
``v0`` is the variance of all the values of the segment, at least ``1e-8``.
For a fixed ``v0`` each is a marginal likelihood, so the chain rule holds:
the references multiply the one-step predictives of ``scipy.stats.t`` and of
``scipy.stats.multivariate_t``, with ``v0`` from ``numpy.var`` of the whole
segment. An enumeration of all segmentations with those likelihoods checks
the recursions. Exact arithmetic at large offsets is in
``tests/test_offline_large_offsets.py``.

The segment log marginals are the table ``P`` of
``offline_changepoint_detection``, so one call checks the likelihood of a
backend through the public function.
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
from tests import _exact_marginals as exact
from tests.test_offline_zero_evidence import MASSES, _log_prior, brute_force_table

V0_FLOOR = 1e-8


def prior_variance(segment):
    return max(float(np.var(segment)), V0_FLOOR)


def independent_features_log_marginal(segment):
    """``ln p(segment)`` as the sum of the log predictives of
    ``scipy.stats.t``. Feature ``k`` is ``Normal(0, variance_k)`` with
    ``variance_k ~ InverseGamma(D / 2, v0 / 2)``. After ``i`` observations
    the posterior is ``InverseGamma((D + i) / 2, (v0 + sum x^2) / 2)``, and
    the predictive is a Student-t with ``D + i`` degrees of freedom and the
    squared scale ``(v0 + sum x^2) / (D + i)``."""
    n, dims = segment.shape
    v0 = prior_variance(segment)
    total = 0.0
    for i in range(n):
        df = dims + i
        scale = np.sqrt((v0 + (segment[:i] ** 2).sum(axis=0)) / df)
        total += stats.t.logpdf(segment[i], df=df, loc=0.0, scale=scale).sum()
    return float(total)


def full_covariance_log_marginal(segment):
    """``ln p(segment)`` as the sum of the log predictives of
    ``scipy.stats.multivariate_t``. An observation is ``Normal(0, C)`` with
    ``C ~ InverseWishart(D, v0 I)``. After ``i`` observations the posterior
    is ``InverseWishart(D + i, v0 I + sum x x^T)``, and the predictive is a
    multivariate Student-t with ``i + 1`` degrees of freedom and the shape
    matrix ``(v0 I + sum x x^T) / (i + 1)``."""
    n, dims = segment.shape
    v0 = prior_variance(segment)
    total = 0.0
    for i in range(n):
        df = i + 1
        shape = (v0 * np.eye(dims) + segment[:i].T @ segment[:i]) / df
        total += stats.multivariate_t.logpdf(
            segment[i], loc=np.zeros(dims), shape=shape, df=df
        )
    return float(total)


# name -> (likelihood class, log marginal of a segment from scipy)
MODELS = {
    "independent_features": (
        off.IndependentFeaturesLikelihood,
        independent_features_log_marginal,
    ),
    "full_covariance": (off.FullCovarianceLikelihood, full_covariance_log_marginal),
}


def series(n, dims, seed):
    """Two regimes with correlated features. The second one has another
    level and another scale, and one value repeats, so a segment of one
    feature has variance 0."""
    rng = np.random.default_rng(seed)
    mixing = np.eye(dims) + 0.4 * rng.standard_normal((dims, dims))
    data = rng.standard_normal((n, dims)) @ mixing.T
    data[n // 2 :] = 2.5 * data[n // 2 :] + 3.0
    data[2] = data[1]
    return data


def segment_log_marginals(data, log_marginal):
    """``loglik[a, b]``, the log marginal likelihood of ``data[a:b]``."""
    return {
        (a, b): log_marginal(data[a:b])
        for a in range(len(data))
        for b in range(a + 1, len(data) + 1)
    }


@pytest.mark.math
@pytest.mark.parametrize("dims", [1, 2, 4])
@pytest.mark.parametrize("model", MODELS)
def test_segment_marginals_match_the_scipy_chain_rule(model, dims, backend):
    # Measured: 1.6e-12 on Torch and 8.5e-14 on Rust. With one feature every
    # segment of one observation has the floor of v0.
    likelihood, log_marginal = MODELS[model]
    n = 24
    data = series(n, dims, seed=3)
    _, P, _ = offline_changepoint_detection(
        data, _log_prior(MASSES["const"](n)), likelihood(device="cpu"), backend=backend
    )
    for (a, b), expected in segment_log_marginals(data, log_marginal).items():
        assert abs(P[a, b - 1].item() - expected) < 1e-10, (a, b)


@pytest.mark.math
@pytest.mark.parametrize("prior_name", sorted(MASSES))
@pytest.mark.parametrize("model", MODELS)
def test_table_and_marginals_match_the_enumeration(model, prior_name, backend):
    # Measured: 8.4e-15 on Torch and 7.1e-15 on Rust.
    likelihood, log_marginal = MODELS[model]
    n = 9
    data = series(n, 2, seed=7)
    mass = MASSES[prior_name](n)
    loglik = segment_log_marginals(data, log_marginal)
    table, evidence = brute_force_table(n, loglik, mass)

    Q, _, Pcp = offline_changepoint_detection(
        data, _log_prior(mass), likelihood(device="cpu"), backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, _log_prior(mass), likelihood(device="cpu"), backend=backend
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
    likelihood, _ = MODELS[model]
    n = 120
    data = torch.as_tensor(series(n, 3, seed=6))
    prior = _log_prior(MASSES["const"](n))
    _, _, Pcp = offline_changepoint_detection(
        data, prior, likelihood(device="cpu"), backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, prior, likelihood(device="cpu"), backend=backend
    )
    assert torch.allclose(log_marginals.exp(), Pcp.exp().sum(0), rtol=1e-9, atol=1e-13)
    # The models see the change of scale, which one observation can hide.
    assert abs(int(log_marginals.argmax()) - (n // 2 - 1)) <= 1


@pytest.mark.math
@pytest.mark.parametrize("model", MODELS)
def test_a_constant_series_has_the_floor_of_the_prior_variance(model, backend):
    # Every segment has variance 0, so v0 is 1e-8 and no value is -inf or
    # NaN. The reference is exact rational arithmetic: the scale matrix has a
    # condition number near 1e9, where scipy.stats.multivariate_t is off by
    # 3e-9. Measured, relative: 1.4e-14 on Torch and 2.3e-15 on Rust.
    likelihood, _ = MODELS[model]
    reference = getattr(exact, model)
    n = 12
    data = np.full((n, 2), 1.5)
    _, P, _ = offline_changepoint_detection(
        data, _log_prior(MASSES["const"](n)), likelihood(device="cpu"), backend=backend
    )
    for a in range(n):
        for b in range(a + 1, n + 1):
            expected = reference(data[a:b].tolist())
            assert abs(P[a, b - 1].item() - expected) <= 1e-12 * abs(expected), (a, b)
