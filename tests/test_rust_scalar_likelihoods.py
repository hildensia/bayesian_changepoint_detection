"""
``backend="rust"`` with ``online_likelihoods.NormalKnownVariance`` and
``online_likelihoods.Poisson``.

``cargo test`` proves the kernels against scipy and an enumeration of all
segmentations (``rust/bcp-core/tests/parity/scalar.rs``). The tests of the
two models in ``test_normal_known_variance.py``, ``test_poisson.py`` and
``test_online_large_offsets.py`` run once per backend through the ``backend``
fixture. This file holds what concerns the Rust backend alone: agreement with
Torch call by call, a float64 reference that says which backend a difference
comes from, and the errors.
"""

from functools import partial

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    _rust_backend,
    constant_hazard,
    get_map_changepoints,
    online_changepoint_detection,
    online_likelihoods,
)
from benchmarks.workloads import make_counts, make_data
from tests._backends import needs_rust
from tests.test_online_large_offsets import three_segments
from tests.test_online_underflow import (
    CASES,
    NormalKnownVarianceReference,
    PoissonReference,
    constant,
    count_series,
    reference_log_bocpd,
)

pytestmark = needs_rust


def hazard(lam):
    return partial(constant_hazard, lam, device="cpu")


def normal(*prior):
    return partial(online_likelihoods.NormalKnownVariance, *prior, device="cpu")


def poisson(*prior):
    return partial(online_likelihoods.Poisson, *prior, device="cpu")


# name -> (data, lam, likelihood factory, max_run_length, tolerance)
#
# The tolerance bounds the absolute difference of a posterior probability
# between the backends. Measured for NormalKnownVariance: at most 5.2e-6. For
# Poisson: 2.1e-4 on the benchmark series here (8.2e-4 on the one of 5,000
# points, which `benchmarks/rust_backend.py agreement` measures), and 7.8e-4
# with a bound on the counts of 150 to 400. Torch computes the Poisson density in float32, as a
# difference of two lgamma terms that reach 1e5 there. Rust computes it in
# float64 (`test_poisson_is_closer_to_float64_than_torch`).
SERIES = {
    "normal-benchmark-1000": (lambda: make_data(1000)[0], 250, normal(), 300, 5e-5),
    "normal-benchmark-streaming-2000": (
        lambda: make_data(2000, segment_length=250)[0],
        250,
        normal(),
        300,
        5e-5,
    ),
    "normal-odd-prior": (
        lambda: three_segments(0.0, length=70, seed=3),
        50,
        normal(0.7, -0.4, 2.5),
        60,
        5e-5,
    ),
    "normal-offset-1e10": (
        lambda: three_segments(1e10, length=70, seed=3),
        50,
        normal(1.0, 1e10, 4.0),
        60,
        5e-5,
    ),
    "normal-length-1": (lambda: np.array([0.7]), 50, normal(), 1, 5e-5),
    "normal-constant": (lambda: np.full(60, 3.0), 50, normal(), 25, 5e-5),
    "poisson-benchmark-1000": (lambda: make_counts(1000)[0], 250, poisson(), 300, 1e-3),
    "poisson-benchmark-streaming-2000": (
        lambda: make_counts(2000, segment_length=250)[0],
        250,
        poisson(),
        300,
        1e-3,
    ),
    "poisson-odd-prior": (
        lambda: make_counts(200, seed=3)[0],
        50,
        poisson(1.5, 0.4),
        60,
        1e-3,
    ),
    "poisson-large-counts": (count_series, 100, poisson(), 30, 4e-3),
    "poisson-zeros": (lambda: np.zeros(60), 50, poisson(), 25, 5e-5),
    "poisson-length-1": (lambda: np.array([3.0]), 50, poisson(), 1, 5e-5),
}


@pytest.mark.behavior
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("name", SERIES)
def test_batch_agrees_with_torch(name, dtype):
    series, lam, likelihood, _, tolerance = SERIES[name]
    data = torch.tensor(series(), dtype=dtype)
    (R, map_run_lengths), (R_rust, map_rust) = (
        online_changepoint_detection(data, hazard(lam), likelihood(), backend=backend)
        for backend in ("torch", "rust")
    )
    for expected, actual in [(R, R_rust), (map_run_lengths, map_rust)]:
        assert type(actual) is torch.Tensor
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        assert actual.is_contiguous()
    difference = (R - R_rust).abs().max().item()
    assert difference <= tolerance, difference
    # Exactly zero where the run length is impossible.
    assert torch.equal(torch.tril(R_rust, diagonal=-1), torch.zeros_like(R_rust))
    assert torch.equal(map_rust, torch.argmax(R_rust, dim=0))
    assert torch.equal(map_rust, map_run_lengths)
    for separation in (0, 5):
        assert torch.equal(
            get_map_changepoints(R_rust, min_separation=separation),
            get_map_changepoints(R, min_separation=separation),
        )


@pytest.mark.behavior
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
@pytest.mark.parametrize("name", [name for name in SERIES if "benchmark" not in name])
def test_streaming_agrees_with_torch(name, bounded):
    series, lam, likelihood, bound, tolerance = SERIES[name]
    values = series()
    on_torch, on_rust = (
        OnlineChangepointDetector(
            hazard(lam),
            likelihood(),
            max_run_length=bound if bounded else None,
            backend=backend,
        )
        for backend in ("torch", "rust")
    )
    for x in torch.tensor(values):
        expected, actual = on_torch.update(x), on_rust.update(x)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert (actual - expected).abs().max().item() <= tolerance
        assert on_rust.map_run_length == on_torch.map_run_length
    assert on_rust.t == on_torch.t == len(values)


@pytest.mark.math
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
@pytest.mark.parametrize("name", ["poisson-rates", "normal-known-variance-level"])
def test_densities_below_the_float32_range_keep_the_posterior(name, bounded):
    # Every predictive density of some observation is below exp(-103). The
    # reference is a float64 recursion on logarithms with scipy densities.
    case = CASES[name]
    data = case.series()
    bound = 30 if bounded else None
    expected = reference_log_bocpd(
        data, case.reference_model(), case.reference_hazard, max_run_length=bound
    )
    detector = OnlineChangepointDetector(
        case.hazard, case.likelihood(), max_run_length=bound, backend="rust"
    )
    for t, x in enumerate(torch.tensor(data), start=1):
        posterior = detector.update(x).double().numpy()
        column = expected[: len(posterior), t]
        # Measured: 9.6e-7 without the bound and 9.1e-5 with it. Torch is
        # within 1.0e-5 and 7.8e-4.
        assert np.abs(posterior - column).max() < 5e-4
        assert detector.map_run_length == column.argmax()


@pytest.mark.math
def test_poisson_is_closer_to_float64_than_torch():
    # scipy.stats.nbinom in a float64 recursion, on the benchmark series
    # with a bound, where the runs are long and the shape of the Gamma
    # posterior passes 1e3.
    data, _ = make_counts(2000, segment_length=250)
    expected = reference_log_bocpd(
        data, PoissonReference(1.0, 1.0), constant(250), max_run_length=300
    )
    worst = {}
    for backend in ("torch", "rust"):
        detector = OnlineChangepointDetector(
            hazard(250), poisson()(), max_run_length=300, backend=backend
        )
        differences = [
            np.abs(posterior.numpy() - expected[: len(posterior), t]).max()
            for t, posterior in enumerate(map(detector.update, data.tolist()), start=1)
        ]
        worst[backend] = max(differences)
    # Measured: Rust 1.6e-5, Torch 2.1e-4.
    assert worst["rust"] < 5e-5
    assert worst["rust"] < worst["torch"]


@pytest.mark.math
def test_poisson_keeps_the_hazard_at_counts_in_the_millions():
    # The log probabilities are near -1e7 here, where float32 values are 1
    # apart, and the logarithm of the hazard is -3.9.
    rng = np.random.default_rng(0)
    data = np.concatenate([rng.poisson(2e6, 30), rng.poisson(3e6, 30)]).astype(float)
    expected = reference_log_bocpd(data, PoissonReference(1.0, 1.0), constant(50))
    R, map_run_lengths = online_changepoint_detection(
        data, hazard(50), poisson()(), backend="rust"
    )
    # Measured: 2.4e-5. Torch is within 4.5e-3.
    assert np.abs(R.numpy() - expected).max() < 1e-4
    assert map_run_lengths.tolist() == expected.argmax(axis=0).tolist()


@pytest.mark.math
def test_normal_matches_a_float64_recursion_on_the_benchmark_series():
    data, _ = make_data(1000)
    expected = reference_log_bocpd(
        data, NormalKnownVarianceReference(1.0, 0.0, 1.0), constant(250)
    )
    R, map_run_lengths = online_changepoint_detection(
        data, hazard(250), normal()(), backend="rust"
    )
    # Measured: 2.9e-6.
    assert np.abs(R.numpy() - expected).max() < 5e-5
    assert map_run_lengths.tolist() == expected.argmax(axis=0).tolist()


# --- errors -------------------------------------------------------------------


def batch(likelihood, data=None):
    data = torch.zeros(5) if data is None else data
    return online_changepoint_detection(data, hazard(50), likelihood, backend="rust")


def streaming(likelihood):
    return OnlineChangepointDetector(hazard(50), likelihood, backend="rust")


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize(
    "likelihood, message",
    [
        (normal(float("inf")), "prior parameter variance"),
        (normal(1e-60), "prior parameter variance"),
        (normal(1.0, float("nan")), "prior parameter mu"),
        (normal(1.0, 0.0, float("inf")), "prior parameter prior_variance"),
        (poisson(float("inf")), "prior parameter alpha"),
        (poisson(1.0, float("inf")), "prior parameter beta"),
    ],
    ids=["variance", "small-variance", "mu", "prior_variance", "alpha", "beta"],
)
def test_a_prior_that_the_python_class_accepts_is_rejected(likelihood, message, run):
    # The classes reject a variance, an alpha or a beta that is not positive.
    # They accept these, and Torch returns NaN or constant densities.
    with pytest.raises(ValueError, match=message):
        run(likelihood())


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize("make", [normal(), poisson()], ids=["normal", "poisson"])
@pytest.mark.parametrize("use", ["pdf", "update_theta"])
def test_a_used_likelihood_is_rejected(make, use, run):
    likelihood = make()
    getattr(likelihood, use)(torch.tensor(2.0))
    with pytest.raises(ValueError, match=f"create a new {type(likelihood).__name__}"):
        run(likelihood)


@pytest.mark.behavior
@pytest.mark.parametrize("make", [normal(), poisson()], ids=["normal", "poisson"])
@pytest.mark.parametrize(
    "data",
    [
        torch.zeros(0),
        torch.zeros(5, 2),
        torch.tensor([0.0, float("inf")]),
        torch.zeros(5, 1, 1),
    ],
    ids=["empty", "two-columns", "inf", "3-d"],
)
def test_a_bad_series_raises_a_value_error_on_both_backends(make, data):
    for backend in ("torch", "rust"):
        with pytest.raises(ValueError):
            online_changepoint_detection(data, hazard(50), make(), backend=backend)


@pytest.mark.behavior
def test_a_series_with_a_value_that_is_no_count_names_its_position():
    with pytest.raises(ValueError, match="observation 2 is not a non-negative integer"):
        batch(poisson()(), torch.tensor([1.0, 0.0, 2.5, 3.0]))


@pytest.mark.behavior
def test_an_overflow_keeps_the_observations_before_it():
    # The squared residual of 1e30 is above the float32 range.
    detector = streaming(normal()())
    detector.update_many([0.1, 0.2])
    before = detector.run_length_posterior
    with pytest.raises(ValueError, match="after observation 2"):
        detector.update(1e30)
    assert detector.t == 2
    assert torch.equal(detector.run_length_posterior, before)
    with pytest.raises(ValueError, match="after observation 3"):
        detector.update_many([0.3, 1e30, 0.4])
    assert detector.t == 3


# --- what the caller's objects look like afterwards ---------------------------


@pytest.mark.behavior
@pytest.mark.parametrize("name", ["normal-odd-prior", "poisson-odd-prior"])
def test_the_likelihood_and_the_data_are_only_read(name):
    series, lam, make, _, tolerance = SERIES[name]
    data = torch.tensor(series())
    before = data.clone()
    likelihood = make()
    R, _ = online_changepoint_detection(data, hazard(lam), likelihood, backend="rust")
    again, _ = online_changepoint_detection(
        data, hazard(lam), likelihood, backend="rust"
    )
    assert torch.equal(R, again)
    assert torch.equal(data, before)
    # It still holds the prior, so the Torch backend can take it.
    on_torch, _ = online_changepoint_detection(data, hazard(lam), likelihood)
    assert (R - on_torch).abs().max().item() <= tolerance


@pytest.mark.behavior
def test_counts_of_any_input_type_give_the_same_result():
    counts = make_counts(60, seed=7)[0]
    expected, _ = batch(poisson()(), torch.tensor(counts))
    for data in (
        counts,
        counts.astype(np.int64),
        counts.astype(np.float32),
        torch.tensor(counts, dtype=torch.long),
        counts.astype(int).tolist(),
        torch.tensor(counts).reshape(-1, 1),
    ):
        R, _ = batch(poisson()(), data)
        assert torch.equal(R, expected)
    detector = streaming(poisson()())
    for x in (3, 3.0, np.int64(3), torch.tensor(3), torch.tensor([3.0])):
        detector.update(x)
    assert detector.t == 5


@pytest.mark.behavior
def test_the_extension_reads_the_model_from_a_tuple():
    native = _rust_backend._load_extension()
    with pytest.raises(ValueError, match="prior parameter beta"):
        native.OnlineDetector(50, ("poisson", 1.0, 0.0))
    with pytest.raises(ValueError, match="prior parameter variance"):
        native.OnlineDetector(50, ("normal_known_variance", -1.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="expected tuple of length 2"):
        native.OnlineDetector(50, ("poisson", 1.0))
    for likelihood in (("poisson", 1.0, 1.0), ("normal_known_variance", 1.0, 0.0, 1.0)):
        detector = native.OnlineDetector(50, likelihood)
        with pytest.raises(ValueError, match="observation 0 has 2 components"):
            detector.update(np.zeros(2))
        with pytest.raises(ValueError, match=r"shape \(n, 1\)"):
            detector.update_many(np.zeros((3, 2)))
        detector.update(2.0)
        assert detector.t == 1
