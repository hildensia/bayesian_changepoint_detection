"""
Offline marginals stay exact for data far from zero (issue #55).

Each offline likelihood is compared with its closed form evaluated on exact
rational sufficient statistics (``tests/_exact_marginals.py``) at data
offsets up to 1e10, with the prior mean at 0 and at the data. Before the
prefix sums were centered, the errors at an offset of 1e8 were 44 nats
(StudentT, prior mean at the data), 17 (MultivariateT), 16
(FullCovariance) and 1.6 (IndependentFeatures). ``NormalKnownVariance``
meets the same bound; ``Poisson`` is checked against 60-digit arithmetic
with a bound set by the float64 rounding of its lgamma terms (see its test).

Every likelihood but the univariate ``StudentT`` is checked on both backends
too, through the table ``P`` of ``offline_changepoint_detection``.
``StudentT``, ``NormalKnownVariance`` and ``Poisson`` are checked there on
two dimensions as well, whose log marginals they sum.
"""

from functools import partial

import pytest
import torch

from bayesian_changepoint_detection import offline_changepoint_detection
from bayesian_changepoint_detection import offline_likelihoods as off
from bayesian_changepoint_detection.priors import const_prior
from tests import _exact_marginals as exact
from tests._backends import needs_rust

pytestmark = pytest.mark.math

OFFSETS = [1e4, 1e6, 1e8, 1e10]
SEGMENTS = [(0, 60), (10, 40), (55, 57)]
# The default of MultivariateT in 2 dimensions: dof0 * I with dof0 = d + 1.
PSI0 = [[3.0, 0.0], [0.0, 3.0]]


def series(offset, dims=None, seed=0):
    gen = torch.Generator().manual_seed(seed)
    shape = (60,) if dims is None else (60, dims)
    return torch.randn(shape, generator=gen, dtype=torch.float64) + offset


def assert_close(value, expected):
    # Relative to the size of the value: float64 cannot do better when the
    # marginal itself is ~1e17 (prior mean at 0, data at 1e10).
    assert abs(value - expected) <= 1e-12 * max(1.0, abs(expected))


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("prior_at_data", [False, True], ids=["mu0=0", "mu0=data"])
def test_student_t(offset, prior_at_data):
    data = series(offset)
    mu0 = offset if prior_at_data else 0.0
    model = off.StudentT(device="cpu", mu0=mu0)
    for t, s in SEGMENTS:
        expected = exact.student_t(data[t:s].tolist(), 1.0, 1.0, 1.0, mu0)
        assert_close(model.pdf(data, t, s), expected)
        assert_close(model.pdf_rows(data, t)[s - t - 1].item(), expected)


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("prior_at_data", [False, True], ids=["mu0=0", "mu0=data"])
def test_multivariate_t(offset, prior_at_data):
    data = series(offset, dims=2, seed=1)
    mu0 = [offset, offset] if prior_at_data else [0.0, 0.0]
    model = off.MultivariateT(device="cpu", mu0=torch.tensor(mu0, dtype=torch.float64))
    for t, s in SEGMENTS:
        expected = exact.multivariate_t(data[t:s].tolist(), 1.0, 3.0, mu0, PSI0)
        assert_close(model.pdf(data, t, s), expected)


def segment_table(data, model, backend):
    """``P`` of the detector: ``P[t, s - 1]`` is the log marginal likelihood
    of ``data[t:s]``."""
    prior = partial(const_prior, p=1.0 / (len(data) + 1))
    return offline_changepoint_detection(data, prior, model, backend=backend)[1]


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("prior_at_data", [False, True], ids=["mu0=0", "mu0=data"])
def test_multivariate_t_on_both_backends(offset, prior_at_data, backend):
    # Measured, relative: 2.9e-15 on Torch and 3.1e-15 on Rust.
    data = series(offset, dims=2, seed=1)
    mu0 = [offset, offset] if prior_at_data else [0.0, 0.0]
    model = off.MultivariateT(device="cpu", mu0=torch.tensor(mu0, dtype=torch.float64))
    P = segment_table(data, model, backend)
    for t, s in SEGMENTS:
        expected = exact.multivariate_t(data[t:s].tolist(), 1.0, 3.0, mu0, PSI0)
        assert_close(P[t, s - 1].item(), expected)


@needs_rust
@pytest.mark.parametrize("noise", [0.0, 1e-3, 1.0])
def test_multivariate_t_across_distant_regimes_on_rust(noise):
    # A regime at 1e8 next to one at 0. The scatter matrix that Torch takes
    # as a difference of prefix sums is indefinite to rounding here, and its
    # log marginals are off by 30 to 51 nats on these three series. The Rust
    # backend adds one term of rank one per observation and is off by at
    # most 4.4e-11 of the value (3.9e-8 nats).
    gen = torch.Generator().manual_seed(3)
    data = noise * torch.randn(40, 2, generator=gen, dtype=torch.float64)
    data[20:] += 1e8
    P = segment_table(data, off.MultivariateT(device="cpu"), "rust")
    for t, s in [(0, 20), (20, 40), (22, 35), (0, 40), (15, 25), (25, 26)]:
        expected = exact.multivariate_t(data[t:s].tolist(), 1.0, 3.0, [0.0, 0.0], PSI0)
        assert abs(P[t, s - 1].item() - expected) <= 1e-9 * max(1.0, abs(expected))


@pytest.mark.parametrize("offset", OFFSETS)
def test_independent_features(offset):
    data = series(offset, dims=3, seed=2)
    model = off.IndependentFeaturesLikelihood(device="cpu")
    for t, s in SEGMENTS:
        assert_close(
            model.pdf(data, t, s), exact.independent_features(data[t:s].tolist())
        )


@pytest.mark.parametrize("offset", OFFSETS)
def test_full_covariance(offset):
    data = series(offset, dims=2, seed=3)
    model = off.FullCovarianceLikelihood(device="cpu")
    for t, s in SEGMENTS:
        assert_close(model.pdf(data, t, s), exact.full_covariance(data[t:s].tolist()))


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("prior_at_data", [False, True], ids=["mu0=0", "mu0=data"])
def test_normal_known_variance(offset, prior_at_data):
    data = series(offset, seed=6)
    mu0 = offset if prior_at_data else 0.0
    model = off.NormalKnownVariance(device="cpu", mu0=mu0)
    for t, s in SEGMENTS:
        expected = exact.normal_known_variance(data[t:s].tolist(), 1.0, mu0, 1.0)
        assert_close(model.pdf(data, t, s), expected)
        assert_close(model.pdf_rows(data, t)[s - t - 1].item(), expected)


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("prior_at_data", [False, True], ids=["mu0=0", "mu0=data"])
def test_normal_known_variance_on_both_backends(offset, prior_at_data, backend):
    # Measured, relative: 8.9e-16 on both backends.
    data = series(offset, seed=6)
    mu0 = offset if prior_at_data else 0.0
    P = segment_table(data, off.NormalKnownVariance(device="cpu", mu0=mu0), backend)
    for t, s in SEGMENTS:
        expected = exact.normal_known_variance(data[t:s].tolist(), 1.0, mu0, 1.0)
        assert_close(P[t, s - 1].item(), expected)


def counts_near(offset):
    gen = torch.Generator().manual_seed(7)
    return torch.poisson(torch.full((60,), 5.0), generator=gen).double() + offset


@pytest.mark.parametrize("offset", [0.0, *OFFSETS])
def test_poisson(offset):
    # Counts near the offset. The log marginal is a difference of lgamma
    # terms of size ~S log S (S the segment total, up to 6e11 here), so the
    # float64 formula carries their rounding: measured 5e-12 relative
    # (7e-3 nats on a log marginal of -1e9 at counts of 1e10), far below any
    # evidence difference between segmentations. The bound is set there,
    # ten times looser than for the Normal models, whose cancellation the
    # centered prefix sums remove.
    counts = counts_near(offset)
    model = off.Poisson(alpha0=1.0, beta0=0.1, device="cpu")
    for t, s in SEGMENTS:
        expected = exact.poisson(counts[t:s].tolist(), 1.0, 0.1)
        value = model.pdf(counts, t, s)
        assert abs(value - expected) <= 1e-11 * max(1.0, abs(expected))


@pytest.mark.parametrize("offset", [0.0, *OFFSETS])
def test_poisson_on_both_backends(offset, backend):
    # The bound of test_poisson. Measured, relative: 4.8e-12 on Torch and
    # 3.3e-12 on Rust.
    counts = counts_near(offset)
    P = segment_table(counts, off.Poisson(alpha0=1.0, beta0=0.1, device="cpu"), backend)
    for t, s in SEGMENTS:
        expected = exact.poisson(counts[t:s].tolist(), 1.0, 0.1)
        assert abs(P[t, s - 1].item() - expected) <= 1e-11 * max(1.0, abs(expected))


@needs_rust
def test_poisson_with_a_large_prior_shape_on_rust():
    # With alpha0 = 1e6 the terms lgamma(alpha0 + S) and lgamma(alpha0) are
    # near 1.3e7, and so are alpha0 log(beta0) and (alpha0 + S) log(beta0 + n).
    # Torch subtracts them. Over every segment of this series it is off by up
    # to 3.0e-9 nats. The Rust backend takes both differences without the
    # cancellation and is off by at most 9.5e-13.
    counts = counts_near(0.0)
    P = segment_table(counts, off.Poisson(alpha0=1e6, beta0=2e5, device="cpu"), "rust")
    for t, s in [*SEGMENTS, (0, 1), (20, 21), (3, 50)]:
        expected = exact.poisson(counts[t:s].tolist(), 1e6, 2e5)
        assert abs(P[t, s - 1].item() - expected) <= 1e-10


@pytest.mark.parametrize("offset", OFFSETS)
def test_independent_features_on_both_backends(offset, backend):
    # Measured, relative: 2.6e-16 on Torch and 2.2e-16 on Rust.
    data = series(offset, dims=3, seed=2)
    P = segment_table(data, off.IndependentFeaturesLikelihood(device="cpu"), backend)
    for t, s in SEGMENTS:
        assert_close(P[t, s - 1].item(), exact.independent_features(data[t:s].tolist()))


@pytest.mark.parametrize("offset", OFFSETS)
def test_full_covariance_on_both_backends(offset, backend):
    # Measured, relative: 6.0e-16 on both backends.
    data = series(offset, dims=2, seed=3)
    P = segment_table(data, off.FullCovarianceLikelihood(device="cpu"), backend)
    for t, s in SEGMENTS:
        assert_close(P[t, s - 1].item(), exact.full_covariance(data[t:s].tolist()))


# name -> (likelihood class, its closed form on exact sums)
XUAN_MURPHY = {
    "independent_features": (
        off.IndependentFeaturesLikelihood,
        exact.independent_features,
    ),
    "full_covariance": (off.FullCovarianceLikelihood, exact.full_covariance),
}


@needs_rust
@pytest.mark.parametrize("noise", [0.0, 1e-3, 1.0])
@pytest.mark.parametrize("model", XUAN_MURPHY)
def test_xuan_murphy_models_across_distant_regimes_on_rust(model, noise):
    # A regime at 1e8 next to one at 0. Torch takes the scatter of a segment
    # as a difference of prefix sums of the data minus the mean of the
    # series, 5e7 away from both regimes. With noise its log marginals are
    # off by 19 to 130 nats on these series. The Rust backend takes the
    # scatter relative to the first observation of the segment and is off by
    # at most 3.5e-15 of the value (4.5e-13 nats). The constant series has
    # the floor of the prior variance, and both backends are within 4.5e-13
    # nats on it.
    likelihood, reference = XUAN_MURPHY[model]
    gen = torch.Generator().manual_seed(3)
    data = noise * torch.randn(40, 2, generator=gen, dtype=torch.float64)
    data[20:] += 1e8
    P = segment_table(data, likelihood(device="cpu"), "rust")
    for t, s in [(0, 20), (20, 40), (22, 35), (0, 40), (15, 25), (25, 26)]:
        assert_close(P[t, s - 1].item(), reference(data[t:s].tolist()))


@pytest.mark.parametrize("offset", OFFSETS)
@pytest.mark.parametrize("model", ["student_t", "normal_known_variance", "poisson"])
def test_two_dimensions_on_both_backends(model, offset, backend):
    # The log marginals of the dimensions are summed. Measured, relative:
    # 1.9e-15 for StudentT, 4.4e-16 for NormalKnownVariance and 4.0e-12 for
    # Poisson, whose bound is that of test_poisson.
    if model == "poisson":
        data = torch.stack([counts_near(offset), counts_near(offset).flip(0)], dim=1)
        likelihood = off.Poisson(alpha0=1.0, beta0=0.1, device="cpu")
        reference = partial(exact.poisson, alpha0=1.0, beta0=0.1)
        bound = 1e-11
    elif model == "student_t":
        data = series(offset, dims=2, seed=8)
        likelihood = off.StudentT(device="cpu", mu0=offset)
        reference = partial(
            exact.student_t, alpha0=1.0, beta0=1.0, kappa0=1.0, mu0=offset
        )
        bound = 1e-12
    else:
        data = series(offset, dims=2, seed=8)
        likelihood = off.NormalKnownVariance(device="cpu", mu0=offset)
        reference = partial(
            exact.normal_known_variance, variance=1.0, mu0=offset, prior_variance=1.0
        )
        bound = 1e-12
    P = segment_table(data, likelihood, backend)
    for t, s in SEGMENTS:
        expected = sum(reference(data[t:s, k].tolist()) for k in range(2))
        assert abs(P[t, s - 1].item() - expected) <= bound * max(1.0, abs(expected))


def test_per_dimension_offsets():
    # Dimensions at very different locations: the flattened prior variance
    # is dominated by the spread of the dimension means.
    gen = torch.Generator().manual_seed(4)
    data = torch.randn(40, 3, generator=gen, dtype=torch.float64)
    data += torch.tensor([1e8, -1e8, 5.0], dtype=torch.float64)
    for model, reference in [
        (off.IndependentFeaturesLikelihood(device="cpu"), exact.independent_features),
        (off.FullCovarianceLikelihood(device="cpu"), exact.full_covariance),
    ]:
        for t, s in [(0, 40), (5, 25)]:
            assert_close(model.pdf(data, t, s), reference(data[t:s].tolist()))


@pytest.mark.parametrize("model", XUAN_MURPHY)
def test_per_dimension_offsets_on_both_backends(model, backend):
    # The series of the test above. Measured, relative: 2.0e-16 on both
    # backends.
    likelihood, reference = XUAN_MURPHY[model]
    gen = torch.Generator().manual_seed(4)
    data = torch.randn(40, 3, generator=gen, dtype=torch.float64)
    data += torch.tensor([1e8, -1e8, 5.0], dtype=torch.float64)
    P = segment_table(data, likelihood(device="cpu"), backend)
    for t, s in [(0, 40), (5, 25)]:
        assert_close(P[t, s - 1].item(), reference(data[t:s].tolist()))


def test_small_offsets_agree_with_the_reference_too():
    # Guards the reference itself: at offset 0 it must match the library,
    # whose formulas are proven against scipy elsewhere.
    data = series(0.0, dims=2, seed=5)
    model = off.MultivariateT(device="cpu")
    psi0 = [[3.0, 0.0], [0.0, 3.0]]
    expected = exact.multivariate_t(data[3:30].tolist(), 1.0, 3.0, [0.0, 0.0], psi0)
    assert_close(model.pdf(data, 3, 30), expected)
