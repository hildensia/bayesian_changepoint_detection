"""
``backend="rust"`` of the offline functions: agreement with the Torch
backend, errors, and the native call.

Other offline tests run once per backend through the ``backend`` fixture,
the enumerations of all segmentations among them. ``cargo test`` proves the
kernel against scipy, exact sums and enumerations. Here the ``behavior``
tests compare the two backends, call by call, on series long enough for the
table to hold entries below ``exp(-745)``, and pin what the Rust backend
rejects.
"""

import math
import re
import signal
import threading
import time
from functools import partial

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    _rust_backend,
    offline_changepoint_detection,
    offline_changepoint_marginals,
    offline_likelihoods,
    online_likelihoods,
)
from bayesian_changepoint_detection.priors import (
    const_prior,
    geometric_prior,
    negative_binomial_prior,
)
from benchmarks.workloads import make_counts, make_data, offline_starts
from tests._backends import needs_rust
from tests.test_offline_transition_rows import _jumps

# Largest difference of a log value between the backends, measured on the
# series below: 3.4e-12 on the benchmark series, 9.2e-9 with level shifts of
# 300 standard deviations (in P, where the prefix sums of both backends lose
# digits), and 1.6e-12 at an offset of 1e10. With MultivariateT: 6.4e-12,
# 1.9e-8 (in Q, where the prefix sums of Torch lose digits) and 3.3e-12.
# With NormalKnownVariance: 3.4e-12, 1.1e-8 and 1.6e-12. With Poisson: 2.2e-11
# on the benchmark counts, and 1.6e-9 on counts whose rate goes from 3 to
# 3,000, where the terms of the marginal are near 5e6. With one of these
# three models or StudentT on 5 dimensions: 3.3e-11. With
# IndependentFeaturesLikelihood and FullCovarianceLikelihood: 3.7e-11, 7.1e-7
# with the level shifts (Torch is off by up to 2.9e-7 from exact sums there,
# and Rust by 3.9e-14) and 7.3e-12 at the offset.
TOLERANCE = {
    "benchmark-1000": 1e-10,
    "jumps-450": 1e-7,
    "offset-1e10": 1e-10,
    "mv-benchmark-600": 1e-10,
    "mv-jumps-450": 1e-7,
    "mv-offset-1e10": 1e-10,
    "normal-benchmark-1000": 1e-10,
    "normal-jumps-450": 1e-7,
    "normal-offset-1e10": 1e-10,
    "poisson-benchmark-1000": 1e-10,
    "poisson-rates-450": 1e-7,
    "columns-benchmark-600": 1e-10,
    "normal-columns-benchmark-600": 1e-10,
    "poisson-columns-benchmark-600": 1e-10,
    "independent-benchmark-600": 1e-10,
    "independent-jumps-450": 1e-5,
    "independent-offset-1e10": 1e-10,
    "full-benchmark-600": 1e-10,
    "full-jumps-450": 1e-5,
    "full-offset-1e10": 1e-10,
}

# Largest difference of a marginal probability between the backends, where
# it is above 1e-10. Measured: 4.3e-10, from the error of Torch above.
SUMS_TOLERANCE = {"independent-jumps-450": 1e-8, "full-jumps-450": 1e-8}

PRIORS = {
    "const": lambda n: partial(const_prior, p=1.0 / (n + 1)),
    "geometric": lambda n: partial(geometric_prior, p=0.02),
    "negative_binomial": lambda n: partial(negative_binomial_prior, k=2, p=0.05),
}


def student_t(**prior):
    return offline_likelihoods.StudentT(device="cpu", **prior)


def multivariate_t(**prior):
    return offline_likelihoods.MultivariateT(device="cpu", **prior)


def normal_known_variance(**prior):
    return offline_likelihoods.NormalKnownVariance(device="cpu", **prior)


def poisson(**prior):
    return offline_likelihoods.Poisson(device="cpu", **prior)


def independent_features():
    return offline_likelihoods.IndependentFeaturesLikelihood(device="cpu")


def full_covariance():
    return offline_likelihoods.FullCovarianceLikelihood(device="cpu")


# One function per offline likelihood of the extension.
LIKELIHOODS = [
    student_t,
    multivariate_t,
    normal_known_variance,
    poisson,
    independent_features,
    full_covariance,
]


def _rate_jumps(n, seed):
    """Counts whose rate cycles through 3, 30, 300 and 3,000."""
    generator = torch.Generator().manual_seed(seed)
    rate = 3.0 * 10.0 ** (torch.arange(n) // 90 % 4).double()
    return torch.poisson(rate, generator=generator)


def _multivariate_jumps(n, seed):
    """``_jumps`` along one direction of three dimensions."""
    generator = torch.Generator().manual_seed(seed + 1)
    noise = torch.randn(n, 3, generator=generator, dtype=torch.float64)
    direction = torch.tensor([1.0, -0.5, 0.25], dtype=torch.float64)
    return (_jumps(n, seed) - noise[:, 0]).unsqueeze(1) * direction + noise


# No parameter of this prior equals another or a round number.
ODD_PSI0 = torch.tensor(
    [[1.9, 0.4, -0.3], [0.4, 0.8, 0.2], [-0.3, 0.2, 1.3]], dtype=torch.float64
)

# name -> (data, the function that makes its likelihood)
SERIES = {
    "benchmark-1000": lambda: (torch.as_tensor(make_data(1000)[0]), student_t),
    "jumps-450": lambda: (_jumps(450, seed=1), student_t),
    "offset-1e10": lambda: (
        torch.as_tensor(make_data(400)[0]) + 1e10,
        partial(student_t, mu0=1e10, alpha0=1.5, beta0=0.7, kappa0=2.5),
    ),
    "mv-benchmark-600": lambda: (
        torch.as_tensor(make_data(600, dims=5)[0]),
        multivariate_t,
    ),
    "mv-jumps-450": lambda: (_multivariate_jumps(450, seed=1), multivariate_t),
    "mv-offset-1e10": lambda: (
        torch.as_tensor(make_data(400, dims=3)[0]) + 1e10,
        partial(
            multivariate_t,
            dof0=4.7,
            kappa0=2.5,
            mu0=torch.full((3,), 1e10, dtype=torch.float64),
            Psi0=ODD_PSI0,
        ),
    ),
    "normal-benchmark-1000": lambda: (
        torch.as_tensor(make_data(1000)[0]),
        normal_known_variance,
    ),
    # The levels go up to 900, so the prior on the mean is wide.
    "normal-jumps-450": lambda: (
        _jumps(450, seed=1),
        partial(normal_known_variance, prior_variance=1e6),
    ),
    "normal-offset-1e10": lambda: (
        torch.as_tensor(make_data(400)[0]) + 1e10,
        partial(normal_known_variance, variance=0.7, mu0=1e10, prior_variance=2.5),
    ),
    "poisson-benchmark-1000": lambda: (torch.as_tensor(make_counts(1000)[0]), poisson),
    "poisson-rates-450": lambda: (
        _rate_jumps(450, seed=1),
        partial(poisson, alpha0=1.5, beta0=0.4),
    ),
    # Five dimensions for the three models that sum over them.
    "columns-benchmark-600": lambda: (
        torch.as_tensor(make_data(600, dims=5)[0]),
        student_t,
    ),
    "normal-columns-benchmark-600": lambda: (
        torch.as_tensor(make_data(600, dims=5)[0]),
        normal_known_variance,
    ),
    "poisson-columns-benchmark-600": lambda: (
        torch.as_tensor(make_counts(600, dims=5)[0]),
        poisson,
    ),
    "independent-benchmark-600": lambda: (
        torch.as_tensor(make_data(600, dims=5)[0]),
        independent_features,
    ),
    "independent-jumps-450": lambda: (
        _multivariate_jumps(450, seed=1),
        independent_features,
    ),
    "independent-offset-1e10": lambda: (
        torch.as_tensor(make_data(400, dims=3)[0]) + 1e10,
        independent_features,
    ),
    "full-benchmark-600": lambda: (
        torch.as_tensor(make_data(600, dims=5)[0]),
        full_covariance,
    ),
    "full-jumps-450": lambda: (_multivariate_jumps(450, seed=1), full_covariance),
    "full-offset-1e10": lambda: (
        torch.as_tensor(make_data(400, dims=3)[0]) + 1e10,
        full_covariance,
    ),
}


def both_backends(function, data, prior, make_likelihood=student_t):
    return [
        function(data, prior, make_likelihood(), backend=backend)
        for backend in ("torch", "rust")
    ]


def log_difference(expected, actual):
    """The largest difference of two log tables, which must have the same
    finite entries."""
    assert type(actual) is torch.Tensor
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float64
    assert actual.device == expected.device
    assert actual.is_contiguous()
    assert not bool(torch.isnan(actual).any())
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(actual), finite)
    assert torch.equal(torch.isneginf(actual), torch.isneginf(expected))
    if not bool(finite.any()):
        return 0.0
    return (actual[finite] - expected[finite]).abs().max().item()


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("prior_name", ["const", "geometric"])
@pytest.mark.parametrize("name", SERIES)
def test_tables_agree_with_torch(name, prior_name):
    data, likelihood = SERIES[name]()
    prior = PRIORS[prior_name](len(data))
    torch_tables, rust_tables = both_backends(
        offline_changepoint_detection, data, prior, likelihood
    )
    for expected, actual in zip(torch_tables, rust_tables):
        difference = log_difference(expected, actual)
        assert difference <= TOLERANCE[name], difference
    Pcp, Pcp_rust = torch_tables[2], rust_tables[2]
    np.testing.assert_allclose(
        Pcp_rust.exp().sum(0).numpy(),
        Pcp.exp().sum(0).numpy(),
        rtol=0,
        atol=SUMS_TOLERANCE.get(name, 1e-10),
    )
    assert offline_starts(Pcp_rust.exp().sum(0)) == offline_starts(Pcp.exp().sum(0))


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("prior_name", sorted(PRIORS))
@pytest.mark.parametrize("name", SERIES)
def test_marginals_agree_with_torch(name, prior_name):
    data, likelihood = SERIES[name]()
    prior = PRIORS[prior_name](len(data))
    expected, actual = both_backends(
        offline_changepoint_marginals, data, prior, likelihood
    )
    difference = log_difference(expected, actual)
    assert difference <= TOLERANCE[name], difference
    assert offline_starts(actual.exp()) == offline_starts(expected.exp())


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("name", ["jumps-450", "mv-jumps-450", "normal-jumps-450"])
def test_the_table_keeps_the_entries_below_the_float64_range(name):
    # The test above compares them with Torch. This one checks that the
    # series has them, and that the row products did not lose them: the
    # reference is the log-space loop of Torch, which takes no product.
    data, likelihood = SERIES[name]()
    n = len(data)
    prior = PRIORS["const"](n)
    _, _, Pcp = offline_changepoint_detection(data, prior, likelihood(), backend="rust")
    finite = Pcp[torch.isfinite(Pcp)]
    assert int((finite < -745).sum()) > 1000
    # Rows are computed until one has less mass than exp(-1000).
    totals = torch.logsumexp(Pcp, dim=1)
    computed = int(torch.isfinite(totals).sum())
    assert computed < n - 1 and totals[computed - 1] < -1000 <= totals[computed - 2]


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("log_mass", [-1e9, -1e12, -1e300])
def test_a_finite_log_prior_far_below_float64_agrees_with_torch(log_mass):
    # Segments shorter than 40 are all but impossible, so whole blocks of a
    # row of Pcp hold log values of a few times log_mass, which a 32-bit
    # exponent of the row products does not cover. Torch takes the
    # log-space sum at this length.
    n = 120
    data = torch.as_tensor(make_data(n)[0])

    def prior(length):
        return log_mass if length < 40 else math.log(1 / (n + 1))

    expected, actual = both_backends(offline_changepoint_detection, data, prior)
    for name, reference, table in zip(("Q", "P", "Pcp"), expected, actual):
        # Relative to the size of a log value, which reaches 3e300 here.
        size = reference.abs().clamp(min=1, max=1e308)
        assert log_difference(reference / size, table / size) < 1e-10, name
    assert float(torch.exp(actual[2]).sum(0).max()) <= 1 + 1e-12
    assert int((actual[2] < log_mass).sum()) > 100


@needs_rust
@pytest.mark.behavior
def test_memory_layouts_and_shapes_give_the_same_result():
    series = torch.as_tensor(make_data(120)[0])
    prior = PRIORS["const"](len(series))
    Q, P, Pcp = offline_changepoint_detection(
        series, prior, student_t(), backend="rust"
    )
    marginals = offline_changepoint_marginals(
        series, prior, student_t(), backend="rust"
    )
    strided = torch.stack([series, series + 1.0], dim=1)[:, 0]
    assert not strided.is_contiguous()
    for data in (strided, series.unsqueeze(1), series.numpy(), series.tolist()):
        tables = offline_changepoint_detection(data, prior, student_t(), backend="rust")
        for expected, actual in zip((Q, P, Pcp), tables):
            assert torch.equal(actual, expected)
        again = offline_changepoint_marginals(data, prior, student_t(), backend="rust")
        assert torch.equal(again, marginals)


@needs_rust
@pytest.mark.behavior
def test_multivariate_memory_layouts_give_the_same_result():
    series = torch.as_tensor(make_data(80, dims=3)[0])
    prior = PRIORS["const"](len(series))
    tables = table(series, prior, multivariate_t())
    log_marginals = marginals(series, prior, multivariate_t())
    strided = torch.cat([series, series + 1.0], dim=1)[:, :3]
    assert not strided.is_contiguous()
    fortran = np.asfortranarray(series.numpy())
    for data in (strided, fortran, series.numpy(), series.tolist()):
        for expected, actual in zip(tables, table(data, prior, multivariate_t())):
            assert torch.equal(actual, expected)
        assert torch.equal(marginals(data, prior, multivariate_t()), log_marginals)


@needs_rust
@pytest.mark.behavior
def test_the_defaults_of_multivariate_t_are_those_of_torch():
    # dims, dof0, mu0 and Psi0 come from the data when they are not given,
    # and one model serves series of different dimensions.
    likelihood = multivariate_t()
    for dims in (1, 2, 4):
        data = torch.as_tensor(make_data(50, dims=dims)[0])
        prior = PRIORS["const"](len(data))
        expected = offline_changepoint_marginals(data, prior, likelihood)
        actual = marginals(data, prior, likelihood)
        assert log_difference(expected, actual) < 1e-11
    # A scalar prior mean is the same in every dimension, as in Torch.
    data = torch.as_tensor(make_data(50, dims=2)[0])
    scalar, vector = (
        multivariate_t(mu0=mu0) for mu0 in (torch.tensor(0.5), torch.tensor([0.5, 0.5]))
    )
    expected = offline_changepoint_marginals(data, prior, scalar)
    assert log_difference(expected, marginals(data, prior, scalar)) < 1e-11
    assert torch.equal(marginals(data, prior, scalar), marginals(data, prior, vector))


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("make_likelihood", LIKELIHOODS)
def test_the_likelihood_and_the_data_are_only_read(make_likelihood):
    data = torch.as_tensor(make_counts(60)[0])
    before = data.clone()
    likelihood = make_likelihood()
    state = dict(vars(likelihood))
    prior = PRIORS["const"](len(data))
    offline_changepoint_detection(data, prior, likelihood, backend="rust")
    offline_changepoint_marginals(data, prior, likelihood, backend="rust")
    assert vars(likelihood) == state  # no statistics were cached on it
    assert torch.equal(data, before)


# --- what the backend rejects -------------------------------------------------


def table(data, prior, likelihood, **kwargs):
    return offline_changepoint_detection(
        data, prior, likelihood, backend="rust", **kwargs
    )


def marginals(data, prior, likelihood, **kwargs):
    return offline_changepoint_marginals(
        data, prior, likelihood, backend="rust", **kwargs
    )


class CustomStudentT(offline_likelihoods.StudentT):
    """A subclass can compute anything."""


class CustomMultivariateT(offline_likelihoods.MultivariateT):
    """So can this one."""


class CustomPoisson(offline_likelihoods.Poisson):
    """And this one."""


class CustomFullCovariance(offline_likelihoods.FullCovarianceLikelihood):
    """And this one."""


UNSUPPORTED = {
    "full_covariance_subclass": lambda: CustomFullCovariance(device="cpu"),
    "multivariate_subclass": lambda: CustomMultivariateT(device="cpu"),
    "online_multivariate": lambda: online_likelihoods.MultivariateT(
        dims=1, device="cpu"
    ),
    "poisson_subclass": lambda: CustomPoisson(device="cpu"),
    "online_poisson": lambda: online_likelihoods.Poisson(device="cpu"),
    "subclass": lambda: CustomStudentT(device="cpu"),
    "online": lambda: online_likelihoods.StudentT(device="cpu"),
}


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize("case", UNSUPPORTED)
def test_an_unsupported_likelihood_names_what_is_supported(case, run):
    # Rejected before the extension is loaded, so this runs without it.
    supported = ", ".join(
        f"offline_likelihoods.{name}"
        for name in (
            "StudentT",
            "MultivariateT",
            "NormalKnownVariance",
            "Poisson",
            "IndependentFeaturesLikelihood",
            "FullCovarianceLikelihood",
        )
    )
    with pytest.raises(ValueError, match=re.escape(f"supports {supported}, got")):
        run(torch.zeros(5), PRIORS["const"](5), UNSUPPORTED[case]())


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_an_accelerator_is_rejected(run):
    # Torch moves an MPS request to the CPU with a warning. The Rust backend
    # does not fall back.
    for device in ("cuda", "mps"):
        with pytest.raises(ValueError, match="runs on the CPU only"):
            run(torch.zeros(5), PRIORS["const"](5), student_t(), device=device)
    likelihood = student_t()
    likelihood.device = torch.device("cuda")
    with pytest.raises(ValueError, match="runs on the CPU only"):
        run(torch.zeros(5), PRIORS["const"](5), likelihood)


@pytest.mark.behavior
def test_an_unknown_backend_is_rejected():
    for function in (offline_changepoint_detection, offline_changepoint_marginals):
        for bad in ("auto", "numpy", None):
            with pytest.raises(ValueError, match="backend must be one of"):
                function(torch.zeros(5), PRIORS["const"](5), student_t(), backend=bad)


@pytest.mark.behavior
def test_the_legacy_truncation_is_rejected():
    with pytest.raises(ValueError, match="computes the exact sum"):
        table(torch.zeros(5), PRIORS["const"](5), student_t(), truncate=-20.0)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("make_likelihood", [student_t, normal_known_variance])
def test_a_prior_mean_per_dimension_is_rejected(make_likelihood):
    # Torch broadcasts it. The extension takes one prior for every dimension.
    data = torch.tensor(make_data(30, dims=3)[0])
    likelihood = make_likelihood(mu0=torch.zeros(3))
    prior = PRIORS["const"](30)
    assert torch.isfinite(offline_changepoint_marginals(data, prior, likelihood)).all()
    with pytest.raises(ValueError, match="only one element tensors"):
        marginals(data, prior, likelihood)


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize("make_likelihood", LIKELIHOODS)
def test_data_without_a_value_per_observation_are_rejected(run, make_likelihood):
    # Rejected before the extension is loaded. Torch sums over the
    # dimensions, so the models that do it give such data a likelihood of 1.
    with pytest.raises(ValueError, match="at least one value per observation"):
        run(torch.zeros(6, 0), PRIORS["const"](6), make_likelihood())


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_gradients_are_rejected(run):
    for make_likelihood in LIKELIHOODS:
        likelihood = make_likelihood()
        data = torch.zeros(6, dtype=torch.float64, requires_grad=True)
        with pytest.raises(ValueError, match="does not compute gradients"):
            run(data, PRIORS["const"](6), likelihood)


def _psi0(*rows):
    return torch.tensor(rows, dtype=torch.float64)


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize(
    "prior, message",
    [
        ({"Psi0": _psi0([2.0, 0.5], [0.4, 2.0])}, "finite and symmetric Psi0"),
        # The other dimension is 1e12 times larger. It must not hide this.
        ({"Psi0": _psi0([1e8, 50.0], [-50.0, 1e-4])}, "finite and symmetric Psi0"),
        ({"Psi0": _psi0([3.0, float("nan")], [1.0, 3.0])}, "finite and symmetric"),
        ({"Psi0": _psi0([3.0, float("inf")], [1.0, 3.0])}, "finite and symmetric"),
        ({"Psi0": torch.eye(3)}, r"Psi0 must have shape \[2, 2\]"),
        ({"mu0": torch.zeros(3)}, "mu0 must hold 2 values"),
        ({"mu0": torch.zeros(1, 2)}, "mu0 must hold 2 values"),
    ],
    ids=["asymmetric", "scales", "nan", "inf", "psi0-shape", "mu0-length", "mu0-2d"],
)
def test_a_multivariate_prior_of_another_shape_is_rejected(prior, message, run):
    # Torch broadcasts these shapes and reads both halves of Psi0.
    with pytest.raises(ValueError, match=message):
        run(torch.zeros(5, 2), PRIORS["const"](5), multivariate_t(**prior))


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_observations_without_a_value_are_rejected(run):
    with pytest.raises(ValueError, match="at least one value per observation"):
        run(torch.zeros(5, 0), PRIORS["const"](5), multivariate_t())


@pytest.mark.behavior
def test_the_prior_is_read_as_the_tuple_of_the_extension():
    # Runs without the extension: what it would receive.
    cpu = torch.device("cpu")
    read = _rust_backend.parse_offline_model(student_t(mu0=2), cpu)
    assert read(torch.zeros(4, 1)) == ("student_t", 1.0, 1.0, 1.0, 2.0)
    read = _rust_backend.parse_offline_model(
        normal_known_variance(variance=2, mu0=3, prior_variance=5), cpu
    )
    assert read(torch.zeros(4)) == ("normal_known_variance", 2.0, 3.0, 5.0)
    read = _rust_backend.parse_offline_model(poisson(alpha0=2, beta0=3), cpu)
    assert read(torch.zeros(4, 1)) == ("poisson", 2.0, 3.0)
    # The same prior for every dimension.
    assert read(torch.zeros(4, 3)) == ("poisson", 2.0, 3.0)
    read = _rust_backend.parse_offline_model(independent_features(), cpu)
    assert read(torch.zeros(4, 3)) == ("independent_features",)
    read = _rust_backend.parse_offline_model(full_covariance(), cpu)
    assert read(torch.zeros(4)) == ("full_covariance",)
    read = _rust_backend.parse_offline_model(multivariate_t(), cpu)
    assert read(torch.zeros(4, 2)) == (
        "multivariate_t",
        3.0,
        1.0,
        [0.0, 0.0],
        [3.0, 0.0, 0.0, 3.0],
    )
    assert read(torch.zeros(4)) == ("multivariate_t", 2.0, 1.0, [0.0], [2.0])
    read = _rust_backend.parse_offline_model(
        multivariate_t(dof0=4.5, kappa0=2, mu0=torch.tensor(0.5), Psi0=ODD_PSI0), cpu
    )
    assert read(torch.zeros(4, 3)) == (
        "multivariate_t",
        4.5,
        2.0,
        [0.5, 0.5, 0.5],
        ODD_PSI0.flatten().tolist(),
    )


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_a_missing_extension_says_how_to_build_it(run, monkeypatch):
    monkeypatch.setattr(_rust_backend, "_native", None)
    for make_likelihood in LIKELIHOODS:
        with pytest.raises(ImportError, match=r"pip install -e \."):
            run(torch.zeros(5), PRIORS["const"](5), make_likelihood())
    # The default backend does not need it.
    offline_changepoint_marginals(torch.zeros(5), PRIORS["const"](5), student_t())


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize(
    "prior",
    [{"alpha0": 0.0}, {"beta0": -1.0}, {"kappa0": float("inf")}, {"mu0": float("nan")}],
    ids=str,
)
def test_a_prior_that_is_no_distribution_is_rejected(prior, run):
    # Torch does not check the parameters: it raises a math domain error or
    # returns NaN, inf or -inf.
    with pytest.raises(ValueError, match="prior parameter"):
        run(torch.zeros(5), PRIORS["const"](5), student_t(**prior))


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize(
    "prior, name",
    [
        ({"variance": float("inf")}, "variance"),
        ({"prior_variance": float("inf")}, "prior_variance"),
        # Times the 5 observations it is beyond float64.
        ({"prior_variance": 1e308}, "prior_variance"),
        ({"mu0": float("nan")}, "mu"),
        ({"mu0": float("inf")}, "mu"),
    ],
    ids=str,
)
def test_a_normal_prior_that_is_no_distribution_is_rejected(prior, name, run):
    # The class rejects a variance that is not positive. Torch accepts these
    # and returns NaN or -inf.
    with pytest.raises(ValueError, match=f"prior parameter {name} is out of range"):
        run(torch.zeros(5), PRIORS["const"](5), normal_known_variance(**prior))


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize(
    "prior, name",
    [
        ({"alpha0": float("inf")}, "alpha"),
        ({"beta0": float("inf")}, "beta"),
        # alpha0 log(1 + n / beta0) is beyond float64.
        ({"alpha0": 1e307, "beta0": 1e-300}, "alpha"),
    ],
    ids=str,
)
def test_a_poisson_prior_that_is_no_distribution_is_rejected(prior, name, run):
    # The class rejects a parameter that is not positive. Torch accepts these
    # and returns NaN.
    with pytest.raises(ValueError, match=f"prior parameter {name} is out of range"):
        run(torch.ones(5), PRIORS["const"](5), poisson(**prior))


@pytest.mark.behavior
@pytest.mark.parametrize(
    "function", [offline_changepoint_detection, offline_changepoint_marginals]
)
@pytest.mark.parametrize("bad", [-1.0, 2.5])
def test_values_that_are_no_counts_are_rejected_on_both_backends(
    bad, function, backend
):
    data = torch.tensor([3.0, 0.0, bad, 4.0, 1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="non-negative integer count"):
        function(data, PRIORS["const"](5), poisson(), backend=backend)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_the_error_for_a_value_that_is_no_count_names_its_position(run):
    data = torch.tensor([3.0, 0.0, 2.5, 4.0, -1.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="observation 2 is not a non-negative"):
        run(data, PRIORS["const"](5), poisson())
    # The first such observation, in any dimension.
    data = torch.tensor(
        [[1.0, 1.0], [1.0, 1.0], [1.0, 2.5], [1.0, 1.0], [-1.0, 1.0]],
        dtype=torch.float64,
    )
    with pytest.raises(ValueError, match="observation 2 is not a non-negative"):
        run(data, PRIORS["const"](5), poisson())


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_counts_whose_sum_is_not_exact_in_float64_are_rejected(run):
    # Torch rounds the prefix sums from 2^53 on.
    half = 2.0**52
    prior = PRIORS["const"](3)
    run(torch.tensor([half, half - 1.0, 0.0], dtype=torch.float64), prior, poisson())
    with pytest.raises(ValueError, match="sum to 2\\^53 or more"):
        run(torch.tensor([half, half, 0.0], dtype=torch.float64), prior, poisson())


INDEFINITE = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize(
    "prior, message",
    [
        # Two dimensions need more than one degree of freedom.
        ({"dof0": 1.0}, "prior parameter dof is out of range"),
        ({"kappa0": 0.0}, "prior parameter kappa is out of range"),
        ({"mu0": torch.tensor([0.0, float("nan")])}, "prior parameter mu is out"),
        ({"Psi0": INDEFINITE}, "prior parameter psi is not positive definite"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_multivariate_prior_that_is_no_distribution_is_rejected(prior, message, run):
    # Torch checks none of these: it returns NaN or the result of another
    # model, or raises an error of a tensor operation.
    with pytest.raises(ValueError, match=message):
        run(torch.zeros(5, 2), PRIORS["const"](5), multivariate_t(**prior))


@needs_rust
@pytest.mark.behavior
def test_a_psi0_symmetric_to_float32_rounding_is_accepted():
    root = torch.tensor([[1.3, 0.2], [-0.4, 0.9]])
    psi0 = (root @ root.T).double()
    psi0[0, 1] *= 1 + 1e-7
    data = torch.as_tensor(make_data(40, dims=2)[0])
    expected, actual = both_backends(
        offline_changepoint_marginals,
        data,
        PRIORS["const"](len(data)),
        partial(multivariate_t, Psi0=psi0),
    )
    # The two backends read the two halves of Psi0 differently.
    assert log_difference(expected, actual) < 1e-5


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_a_length_prior_that_is_no_number_is_rejected(run):
    with pytest.raises(ValueError, match="log prior mass of segment length 3"):
        run(
            torch.zeros(5),
            lambda length: float("nan") if length == 3 else math.log(0.1),
            student_t(),
        )


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_a_scatter_beyond_float64_is_rejected(run):
    # Torch returns NaN in Q and -inf marginals for this series.
    data = torch.tensor([1e200, -1e200, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="overflow float64"):
        run(data, PRIORS["const"](3), student_t())
    with pytest.raises(ValueError, match="overflow float64"):
        run(torch.stack([data, data], dim=1), PRIORS["const"](3), multivariate_t())
    with pytest.raises(ValueError, match="overflow float64"):
        run(data, PRIORS["const"](3), normal_known_variance())


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize("make_likelihood", [independent_features, full_covariance])
def test_squares_beyond_float64_are_rejected(run, make_likelihood):
    # These models take the squares of the data, so a constant series is
    # enough. Torch returns -inf for every segment, in Q and for every
    # marginal.
    data = torch.full((3, 2), 1e200, dtype=torch.float64)
    with pytest.raises(ValueError, match="squares of the observations overflow"):
        run(data, PRIORS["const"](3), make_likelihood())


# --- the native call and the interpreter --------------------------------------


STUDENT_T = ("student_t", 1.0, 1.0, 1.0, 0.0)


def native_marginals(n):
    """A call that stays in the extension for ``O(n^2)`` operations."""
    extension = _rust_backend._load_extension()
    log_prior = np.full(n, -math.log(n + 1))
    return extension.offline_changepoint_marginals(
        np.zeros((n, 1)), log_prior, STUDENT_T
    )


@needs_rust
@pytest.mark.behavior
def test_the_extension_rejects_tables_of_another_shape_or_order():
    extension = _rust_backend._load_extension()
    data, log_prior = np.zeros((4, 1)), np.full(4, math.log(0.2))
    Q, P, Pcp = np.empty(4), np.empty((4, 4)), np.empty((3, 3))
    run = extension.offline_changepoint_detection
    run(data, log_prior, Q, P, Pcp, STUDENT_T)
    with pytest.raises(ValueError, match="C-contiguous with shapes"):
        run(data, log_prior, Q, P, np.empty((4, 4)), STUDENT_T)
    # Rows of a Fortran-ordered table would be written as its columns.
    with pytest.raises(ValueError, match="C-contiguous with shapes"):
        run(data, log_prior, Q, np.empty((4, 4), order="F"), Pcp, STUDENT_T)
    with pytest.raises(ValueError, match="covers 2 segment lengths"):
        extension.offline_changepoint_marginals(data, log_prior[:2], STUDENT_T)


@needs_rust
@pytest.mark.behavior
def test_the_extension_rejects_a_likelihood_that_does_not_fit_the_data():
    marginals = _rust_backend._load_extension().offline_changepoint_marginals
    log_prior = np.full(4, math.log(0.2))
    multivariate = ("multivariate_t", 3.0, 1.0, [0.0, 0.0], [3.0, 0.0, 0.0, 3.0])
    assert marginals(np.zeros((4, 2)), log_prior, multivariate).shape == (3,)
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        marginals(np.zeros((4, 3)), log_prior, multivariate)
    with pytest.raises(ValueError, match="psi must hold 4 values"):
        marginals(np.zeros((4, 2)), log_prior, (*multivariate[:4], [3.0, 3.0]))
    # The other models take any number of values per observation, but one.
    for model in (
        STUDENT_T,
        ("normal_known_variance", 1.0, 0.0, 1.0),
        ("poisson", 1.0, 1.0),
        ("independent_features",),
        ("full_covariance",),
    ):
        for dims in (1, 2):
            assert marginals(np.zeros((4, dims)), log_prior, model).shape == (3,)
        with pytest.raises(ValueError, match="at least one value per observation"):
            marginals(np.zeros((4, 0)), log_prior, model)
    with pytest.raises(ValueError, match="takes no parameters, got 1"):
        marginals(np.zeros((4, 1)), log_prior, ("full_covariance", 1.0))
    with pytest.raises(ValueError, match="unknown likelihood"):
        marginals(np.zeros((4, 1)), log_prior, ("gamma",))


@needs_rust
@pytest.mark.behavior
def test_other_threads_run_during_a_native_call():
    worker = threading.Thread(target=native_marginals, args=(6000,))
    ticks = 0
    worker.start()
    while worker.is_alive():
        time.sleep(0.001)
        ticks += 1
    # The call takes about a second. With the GIL held there would be no
    # tick until its end.
    assert ticks > 10


@needs_rust
@pytest.mark.behavior
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs POSIX timers")
def test_a_signal_interrupts_a_native_call():
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.05)
    start = time.perf_counter()
    try:
        with pytest.raises(KeyboardInterrupt):
            native_marginals(60_000)  # more than a minute
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert time.perf_counter() - start < 5
