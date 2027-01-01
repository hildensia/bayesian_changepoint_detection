"""
Offline marginals stay exact when the regimes of a series sit at very
different levels.

``tests/test_offline_large_offsets.py`` moves a whole series away from zero.
Here one regime is near 0 and the next near 1e8, or the level shifts by
hundreds of standard deviations, so no single shift of the series centers
every segment. Each offline likelihood is compared with its closed form on
exact rational sufficient statistics (``tests/_exact_marginals.py``),
through the table ``P`` of ``offline_changepoint_detection`` on both
backends.

Up to 1.3.1 the Torch backend took the scatter of a segment as a difference
of prefix sums of the data minus the mean of the series. On the series of
``distant_regimes`` with noise its log marginals were off by up to 0.65 nats
(``StudentT``), 14 (``NormalKnownVariance``), 51 (``MultivariateT``),
61 (``IndependentFeaturesLikelihood``) and 130
(``FullCovarianceLikelihood``).
"""

from functools import partial

import pytest
import torch

from bayesian_changepoint_detection import offline_changepoint_detection
from bayesian_changepoint_detection import offline_likelihoods as off
from bayesian_changepoint_detection.priors import const_prior
from tests import _exact_marginals as exact

pytestmark = pytest.mark.math

# The default of MultivariateT in 2 dimensions: dof0 * I with dof0 = d + 1.
PSI0 = [[3.0, 0.0], [0.0, 3.0]]

# name -> (likelihood, its closed form on exact sums, dimensions of the data)
MODELS = {
    "student_t": (
        partial(off.StudentT, device="cpu"),
        partial(exact.student_t, alpha0=1.0, beta0=1.0, kappa0=1.0, mu0=0.0),
        1,
    ),
    "normal_known_variance": (
        partial(off.NormalKnownVariance, device="cpu"),
        partial(exact.normal_known_variance, variance=1.0, mu0=0.0, prior_variance=1.0),
        1,
    ),
    "multivariate_t": (
        partial(off.MultivariateT, device="cpu"),
        partial(exact.multivariate_t, kappa0=1.0, dof0=3.0, mu0=[0.0, 0.0], psi0=PSI0),
        2,
    ),
    "independent_features": (
        partial(off.IndependentFeaturesLikelihood, device="cpu"),
        exact.independent_features,
        2,
    ),
    "full_covariance": (
        partial(off.FullCovarianceLikelihood, device="cpu"),
        exact.full_covariance,
        2,
    ),
}


# The Rust models of these two take the scatter of a segment as the Torch
# classes did up to 1.3.1, and are off by up to 0.65 and 12 nats on the
# series of ``distant_regimes``.
RUST_PREFIX_SUMS = {"student_t", "normal_known_variance"}


def segment_table(data, model, backend):
    """``P`` of the detector: ``P[t, s - 1]`` is the log marginal likelihood
    of ``data[t:s]``."""
    prior = partial(const_prior, p=1.0 / (len(data) + 1))
    return offline_changepoint_detection(data, prior, model, backend=backend)[1]


def distant_regimes(noise, dims):
    """20 observations near 0, then 20 near 1e8."""
    gen = torch.Generator().manual_seed(3)
    data = noise * torch.randn(40, 2, generator=gen, dtype=torch.float64)
    data[20:] += 1e8
    return data[:, 0] if dims == 1 else data


# Inside each regime, across the change, and of length one and two.
DISTANT_SEGMENTS = [
    (0, 20),
    (20, 40),
    (22, 35),
    (0, 40),
    (15, 25),
    (25, 26),
    (19, 21),
    (0, 21),
    (19, 40),
]


@pytest.mark.parametrize("noise", [0.0, 1e-3, 1.0])
@pytest.mark.parametrize("model", MODELS)
def test_a_regime_near_1e8_next_to_one_near_0(model, noise, backend, request):
    # Measured, relative to the value: at most 1.9e-14 on Torch, and 3.5e-15
    # on Rust for the models that are not expected to fail. MultivariateT
    # has its own bound in the test below.
    if model == "multivariate_t":
        pytest.skip("test_multivariate_t_across_distant_regimes")
    if backend == "rust" and model in RUST_PREFIX_SUMS and noise > 0:
        request.applymarker(
            pytest.mark.xfail(
                strict=True,
                reason="the Rust model still takes the scatter from prefix "
                "sums of the data minus the mean of the series",
            )
        )
    likelihood, reference, dims = MODELS[model]
    data = distant_regimes(noise, dims)
    P = segment_table(data, likelihood(), backend)
    for t, s in DISTANT_SEGMENTS:
        expected = reference(data[t:s].tolist())
        assert abs(P[t, s - 1].item() - expected) <= 1e-12 * max(1.0, abs(expected))


@pytest.mark.parametrize("noise", [0.0, 1e-3, 1.0])
def test_multivariate_t_across_distant_regimes(noise, backend):
    # A segment that holds both regimes has a scale matrix Psi_n of
    # condition number near 1e16: the change is 1e8 in both dimensions and
    # the noise is at most 1. Both backends keep a triangular factor of it
    # and never form the matrix, which loses half the digits a float64
    # holds and not all of them. Rust adds one observation at a time to the
    # factor. Torch joins factors in log2(m) rounds, each with its own
    # rounding. Measured, relative to the value: at most 1.3e-9 on Torch
    # (1.1e-6 nats) and 1.8e-10 on Rust (8.5e-8 nats). On the segments
    # inside one regime both are within 2.0e-13 nats.
    likelihood, reference, dims = MODELS["multivariate_t"]
    data = distant_regimes(noise, dims)
    P = segment_table(data, likelihood(), backend)
    bound = 1e-8 if backend == "torch" else 1e-9
    for t, s in DISTANT_SEGMENTS:
        expected = reference(data[t:s].tolist())
        assert abs(P[t, s - 1].item() - expected) <= bound * max(1.0, abs(expected))


def level_shifts(dims):
    """Three regimes of 20 observations with unit noise at the levels 0,
    300 and -500."""
    gen = torch.Generator().manual_seed(11)
    data = torch.randn(60, 2, generator=gen, dtype=torch.float64)
    data[20:40] += 300.0
    data[40:] -= 500.0
    return data[:, 0] if dims == 1 else data


LEVEL_SEGMENTS = [(0, 20), (20, 40), (40, 60), (23, 37), (0, 60), (15, 45), (39, 41)]


@pytest.mark.parametrize("model", MODELS)
def test_level_shifts_of_hundreds_of_standard_deviations(model, backend):
    # Measured, relative to the value: at most 3.5e-15 on both backends but
    # for two cases. MultivariateT on Torch is at 9.0e-13 (3.2e-11 nats),
    # where the Cholesky factor of a segment across a shift has lost digits
    # and not enough of them for the slower factorization. StudentT and
    # NormalKnownVariance on Rust are at 3.2e-13, from their prefix sums.
    likelihood, reference, dims = MODELS[model]
    data = level_shifts(dims)
    P = segment_table(data, likelihood(), backend)
    for t, s in LEVEL_SEGMENTS:
        expected = reference(data[t:s].tolist())
        assert abs(P[t, s - 1].item() - expected) <= 1e-11 * max(1.0, abs(expected))


def test_poisson_with_a_regime_of_counts_near_1e8(backend):
    # The counts are not centered: the marginal needs their sum, which is
    # exact below 2**53. The bound is that of test_poisson in
    # tests/test_offline_large_offsets.py, set by the rounding of the
    # lgamma terms. Measured, relative: 2.1e-13 on both backends.
    gen = torch.Generator().manual_seed(7)
    counts = torch.poisson(torch.full((40,), 5.0), generator=gen).double()
    counts[20:] += 1e8
    P = segment_table(counts, off.Poisson(alpha0=1.0, beta0=0.1, device="cpu"), backend)
    for t, s in DISTANT_SEGMENTS:
        expected = exact.poisson(counts[t:s].tolist(), 1.0, 0.1)
        assert abs(P[t, s - 1].item() - expected) <= 1e-11 * max(1.0, abs(expected))
