"""
Multivariate data for the offline ``StudentT``, ``NormalKnownVariance`` and
``Poisson``, on both backends.

These classes treat data of shape ``[T, D]`` as ``D`` independent series with
one prior, and sum their log marginals. The reference is the chain rule of
``scipy`` one-step predictives of each dimension, which shares no formula
with either backend.
"""

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    offline_changepoint_detection,
    offline_changepoint_marginals,
)
from bayesian_changepoint_detection import offline_likelihoods as off
from tests.test_offline_scalar_likelihoods import MODELS as SCALAR_MODELS
from tests.test_offline_scalar_likelihoods import chain_rule, normal_series
from tests.test_offline_zero_evidence import MASSES, _log_prior
from tests.test_studentt_exactness import sequential_log_marginal

# (alpha0, beta0, kappa0, mu0), with no parameter equal to another.
STUDENT_T_PRIOR = (1.5, 0.7, 2.5, -0.4)
DIMS = 3


def student_t():
    alpha0, beta0, kappa0, mu0 = STUDENT_T_PRIOR
    return off.StudentT(
        device="cpu", alpha0=alpha0, beta0=beta0, kappa0=kappa0, mu0=mu0
    )


def student_t_segments(column):
    """``loglik[a, b]`` of one dimension from ``scipy.stats.t``."""
    return {
        (a, b): sequential_log_marginal(column[a:b], *STUDENT_T_PRIOR)
        for a in range(len(column))
        for b in range(a + 1, len(column) + 1)
    }


# name -> (series of one dimension, likelihood, loglik[a, b] of one dimension)
MODELS = {
    "student_t": (normal_series, student_t, student_t_segments),
    **{
        name: (
            series,
            likelihood,
            lambda column, p=log_predictive: chain_rule(column, p),
        )
        for name, (series, likelihood, log_predictive) in SCALAR_MODELS.items()
    },
}


def columns(series, n):
    """``DIMS`` series with different seeds, as the columns of one array."""
    return np.stack([series(n, seed=11 + k) for k in range(DIMS)], axis=1)


@pytest.mark.math
@pytest.mark.parametrize("model", MODELS)
def test_segment_marginals_are_the_sum_of_the_chain_rules(model, backend):
    # Measured: 3.4e-13 on both backends.
    series, likelihood, segments = MODELS[model]
    n = 24
    data = columns(series, n)
    _, P, _ = offline_changepoint_detection(
        data, _log_prior(MASSES["const"](n)), likelihood(), backend=backend
    )
    per_dimension = [segments(data[:, k]) for k in range(DIMS)]
    for a, b in per_dimension[0]:
        expected = sum(loglik[a, b] for loglik in per_dimension)
        assert abs(P[a, b - 1].item() - expected) < 1e-10, (a, b)


@pytest.mark.behavior
@pytest.mark.parametrize("model", MODELS)
def test_marginals_equal_the_column_sums_of_the_table(model, backend):
    series, likelihood, _ = MODELS[model]
    n = 120
    data = torch.as_tensor(columns(series, n))
    prior = _log_prior(MASSES["const"](n))
    _, _, Pcp = offline_changepoint_detection(
        data, prior, likelihood(), backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, prior, likelihood(), backend=backend
    )
    assert torch.allclose(log_marginals.exp(), Pcp.exp().sum(0), rtol=1e-9, atol=1e-13)
    assert int(log_marginals.argmax()) == n // 2 - 1


@pytest.mark.behavior
@pytest.mark.parametrize("model", MODELS)
def test_one_column_is_the_univariate_series(model, backend):
    series, likelihood, _ = MODELS[model]
    n = 40
    data = torch.as_tensor(series(n, seed=5))
    prior = _log_prior(MASSES["const"](n))
    flat = offline_changepoint_detection(data, prior, likelihood(), backend=backend)
    column = offline_changepoint_detection(
        data.unsqueeze(1), prior, likelihood(), backend=backend
    )
    for expected, table in zip(flat, column):
        assert torch.equal(expected, table)
