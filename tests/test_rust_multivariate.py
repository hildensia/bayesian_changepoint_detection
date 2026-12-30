"""
``backend="rust"`` with ``online_likelihoods.MultivariateT``.

``cargo test`` proves the kernel against scipy, an enumeration and exact
rational arithmetic (``rust/bcp-core/tests/parity/multivariate.rs``). The
tests of the multivariate model in the other files run once per backend
through the ``backend`` fixture. This file holds what concerns the Rust
backend alone: agreement with Torch call by call, densities below the float32
range, and the errors.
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
from benchmarks.workloads import make_data
from tests._backends import needs_rust
from tests.test_online_underflow import CASES, reference_log_bocpd

pytestmark = needs_rust

# Largest absolute difference of a posterior probability between the backends.
# The state is float32 on both sides. Measured on the series below: at most
# 2.1e-5, and 4.7e-5 in 20 dimensions with a bound on the run length.
TOLERANCE = 5e-5
TOLERANCE_20_DIMENSIONS = 5e-4


def hazard(lam):
    return partial(constant_hazard, lam, device="cpu")


def correlated(dims, n_obs, seed, offset=0.0):
    """Two segments of correlated Gaussian vectors, the second one shifted."""
    rng = np.random.default_rng(seed)
    mixing = np.eye(dims) + 0.4 * rng.standard_normal((dims, dims))
    data = rng.standard_normal((n_obs, dims)) @ mixing.T
    data[n_obs // 2 :] += 3.0
    return data + offset


def odd_prior():
    # No parameter equals another or a round number, and the matrix is not
    # diagonal.
    covariance = torch.tensor([[1.9, 0.4, -0.3], [0.4, 0.8, 0.2], [-0.3, 0.2, 1.3]])
    return online_likelihoods.MultivariateT(
        dims=3,
        dof=4.7,
        kappa=2.5,
        mu=torch.tensor([-0.4, 0.3, 1.1]),
        scale=torch.linalg.inv(covariance),
        device="cpu",
    )


def default_prior(dims, offset=0.0):
    return online_likelihoods.MultivariateT(
        dims=dims, mu=torch.full((dims,), offset, dtype=torch.float64), device="cpu"
    )


# name -> (data, lam, likelihood factory, max_run_length)
SERIES = {
    "benchmark-5d-1000": lambda: (
        make_data(1000, dims=5)[0],
        250,
        partial(default_prior, 5),
        300,
    ),
    "odd-prior-3d": lambda: (correlated(3, 200, seed=1), 50, odd_prior, 60),
    "offset-1e6-2d": lambda: (
        correlated(2, 200, seed=2, offset=1e6),
        50,
        partial(default_prior, 2, 1e6),
        60,
    ),
    "one-dimension": lambda: (
        correlated(1, 200, seed=3),
        50,
        partial(default_prior, 1),
        60,
    ),
    "20-dimensions": lambda: (
        correlated(20, 200, seed=4),
        50,
        partial(default_prior, 20),
        60,
    ),
    "length-1": lambda: (correlated(3, 1, seed=5), 50, odd_prior, 1),
    "constant": lambda: (np.full((60, 2), 3.0), 50, partial(default_prior, 2), 25),
}


def tolerance(name):
    return TOLERANCE_20_DIMENSIONS if name == "20-dimensions" else TOLERANCE


@pytest.mark.behavior
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("name", SERIES)
def test_batch_agrees_with_torch(name, dtype):
    values, lam, likelihood, _ = SERIES[name]()
    data = torch.tensor(values, dtype=dtype)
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
    assert difference <= tolerance(name), difference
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
@pytest.mark.parametrize(
    "name", [name for name in SERIES if name != "benchmark-5d-1000"]
)
def test_streaming_agrees_with_torch(name, bounded):
    values, lam, likelihood, bound = SERIES[name]()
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
        assert (actual - expected).abs().max().item() <= tolerance(name)
    assert on_rust.t == on_torch.t == len(values)


@pytest.mark.math
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
def test_densities_below_the_float32_range_keep_the_posterior(bounded):
    # After the jump every predictive density is below exp(-103). The
    # reference is a float64 recursion on logarithms, written in NumPy.
    case = CASES["multivariate-t-jump"]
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
        # Measured: 1.4e-6 without the bound and 1.3e-5 with it.
        assert np.abs(posterior - column).max() < (
            case.bounded_tolerance if bounded else case.tolerance
        )
        assert detector.map_run_length == column.argmax()


# --- errors -------------------------------------------------------------------


def batch(likelihood, data=None):
    data = torch.zeros(5, likelihood.dims) if data is None else data
    return online_changepoint_detection(data, hazard(50), likelihood, backend="rust")


def streaming(likelihood, data=None):
    return OnlineChangepointDetector(hazard(50), likelihood, backend="rust")


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize(
    "prior, message",
    [
        ({"dof": 1.0}, "prior parameter dof"),
        ({"kappa": 0.0}, "prior parameter kappa"),
        ({"mu": torch.tensor([0.0, float("nan")])}, "prior parameter mu"),
        (
            {"scale": torch.tensor([[1.0, 0.0], [0.0, -1.0]])},
            "scale_inv is not positive definite",
        ),
    ],
    ids=["dof", "kappa", "mu", "scale"],
)
def test_a_prior_that_is_no_distribution_is_rejected(prior, message, run):
    # Torch does not check the prior: it returns NaN densities, or adds a
    # jitter to a matrix that it cannot factor.
    likelihood = online_likelihoods.MultivariateT(dims=2, **prior, device="cpu")
    with pytest.raises(ValueError, match=message):
        run(likelihood)


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
def test_a_used_likelihood_is_rejected(run):
    likelihood = online_likelihoods.MultivariateT(dims=2, device="cpu")
    likelihood.update_theta(torch.zeros(2))
    with pytest.raises(ValueError, match="create a new MultivariateT"):
        run(likelihood)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "data",
    [
        torch.zeros(0, 2),
        torch.zeros(5),
        torch.zeros(5, 3),
        torch.zeros(2, 5),
        torch.tensor([[0.0, 1.0], [float("inf"), 0.0]]),
        torch.zeros(5, 2, 1),
    ],
    ids=["empty", "one-dimensional", "three-columns", "transposed", "inf", "3-d"],
)
def test_a_bad_series_raises_what_torch_raises(data):
    errors = []
    for backend in ("torch", "rust"):
        with pytest.raises(ValueError) as raised:
            online_changepoint_detection(
                data,
                hazard(50),
                online_likelihoods.MultivariateT(dims=2, device="cpu"),
                backend=backend,
            )
        errors.append(str(raised.value))
    assert errors[0] == errors[1]


@pytest.mark.behavior
def test_a_bad_observation_leaves_the_detector_as_it_was():
    detector = streaming(online_likelihoods.MultivariateT(dims=2, device="cpu"))
    detector.update_many(torch.tensor([[0.1, 0.2], [0.3, -0.1]]))
    before = detector.run_length_posterior
    for bad in ([0.1, float("nan")], [0.1, float("inf")]):
        with pytest.raises(ValueError, match="observation 2 is NaN or Inf"):
            detector.update(bad)
    # The squared residual of 1e30 is above the float32 range.
    with pytest.raises(ValueError, match="after observation 2"):
        detector.update([1e30, 0.0])
    with pytest.raises(ValueError, match="after observation 3"):
        detector.update_many([[0.2, 0.2], [1e30, 0.0], [0.1, 0.1]])
    assert detector.t == 3
    detector.update([0.1, 0.1])
    assert detector.t == 4
    assert before.shape == (3,)


# --- what the caller's objects look like afterwards ---------------------------


@pytest.mark.behavior
def test_the_likelihood_and_the_data_are_only_read():
    data = torch.tensor(correlated(3, 80, seed=6))
    before = data.clone()
    likelihood = odd_prior()
    R, _ = batch(likelihood, data)
    again, _ = batch(likelihood, data)
    assert torch.equal(R, again)
    assert torch.equal(data, before)
    # It still holds the prior, so the Torch backend can take it.
    on_torch, _ = online_changepoint_detection(data, hazard(50), likelihood)
    assert (R - on_torch).abs().max().item() <= TOLERANCE


@pytest.mark.behavior
def test_memory_layouts_and_input_types_give_the_same_result():
    rows = torch.tensor(correlated(3, 60, seed=7))
    expected, _ = batch(odd_prior(), rows)
    wide = torch.cat([rows, -rows], dim=1)
    for data in (
        wide[:, :3],
        rows.T.contiguous().T,
        torch.stack([rows, rows], dim=1)[:, 0],
        rows.clone().requires_grad_(),
        rows.numpy(),
        np.asfortranarray(rows.numpy()),
        rows.tolist(),
    ):
        R, _ = batch(odd_prior(), data)
        assert torch.equal(R, expected)
        assert not R.requires_grad
    detector = streaming(odd_prior())
    detector.update_many(wide[:, :3])
    assert torch.equal(detector.run_length_posterior, expected[:, -1])
    one_by_one = streaming(odd_prior())
    for x in (rows.T.contiguous().T, rows.numpy(), rows.tolist()):
        one_by_one.update(x[0])
    assert one_by_one.t == 3


@pytest.mark.behavior
def test_the_extension_checks_the_shape_of_its_arguments():
    native = _rust_backend._load_extension()
    likelihood = ("multivariate_t", 3.0, 1.0, [0.0, 0.0], [1.0, 0.0, 0.0, 1.0])
    out = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        native.online_changepoint_detection(np.zeros((3, 3)), out, 50, likelihood)
    with pytest.raises(ValueError, match="scale_inv must hold 4 values, got 3"):
        native.OnlineDetector(50, (*likelihood[:4], [1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match='unknown likelihood "poisson"'):
        native.OnlineDetector(50, ("poisson", 1.0, 1.0))
    detector = native.OnlineDetector(50, likelihood)
    with pytest.raises(ValueError, match="observation 0 has 1 components"):
        detector.update(0.5)
    with pytest.raises(ValueError, match="observation 0 has 3 components"):
        detector.update(np.zeros(3))
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        detector.update_many(np.zeros((3, 1)))
    assert detector.t == 0
    # A row of a Fortran-ordered matrix is not contiguous.
    detector.update(np.asfortranarray(np.ones((2, 2)))[0])
    assert detector.t == 1
