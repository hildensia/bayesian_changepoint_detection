"""
Tests for ``OnlineChangepointDetector``, the incremental online detector.

The ``math`` tests compare it with ``reference_mv_bocpd`` in
``tests/_reference_bocpd.py``, a NumPy/scipy implementation written from
Adams & MacKay (2007) and Murphy (2007) that shares no code with the
library, with and without the run-length bound. The ``behavior`` tests pin
its agreement with ``online_changepoint_detection`` (the same recursion
through a second code path), the bound, and the input checks.
"""

import pickle
from functools import partial

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    changepoint_probabilities,
    constant_hazard,
    online_changepoint_detection,
)
from bayesian_changepoint_detection.online_likelihoods import (
    BaseLikelihood,
    MultivariateT,
    Poisson,
    StudentT,
)
from tests._backends import needs_rust
from tests._reference_bocpd import reference_mv_bocpd

HAZARD = partial(constant_hazard, 40, device="cpu")


def mean_shift(seed, n=60, shift=3.0, dims=None):
    gen = torch.Generator().manual_seed(seed)
    shape = (n,) if dims is None else (n, dims)
    first = torch.randn(shape, generator=gen)
    second = torch.randn(shape, generator=gen) + shift
    return torch.cat([first, second])


def stream(detector, data):
    """Feed ``data`` and collect the posterior after every observation."""
    return [detector.update(x) for x in data]


def reference(X, max_run_length=None):
    dims = X.shape[1]
    return reference_mv_bocpd(
        X.numpy().astype(np.float64),
        lam=40,
        dof0=dims + 1,
        kappa0=1.0,
        mu0=np.zeros(dims),
        W0=np.eye(dims) / (dims + 1),  # the library default
        max_run_length=max_run_length,
    )


@pytest.mark.math
def test_matches_the_numpy_reference(backend):
    X = mean_shift(0, n=30, dims=2)
    expected = reference(X)
    detector = OnlineChangepointDetector(
        HAZARD, MultivariateT(dims=2, device="cpu"), backend=backend
    )
    for t, posterior in enumerate(stream(detector, X)):
        column = expected[: t + 2, t + 1]
        assert np.abs(posterior.numpy() - column).max() < 1e-5


@pytest.mark.math
@pytest.mark.parametrize("max_run_length", [1, 5, 20])
def test_bounded_run_length_matches_the_truncated_reference(max_run_length, backend):
    X = mean_shift(1, n=30, dims=2)
    expected = reference(X, max_run_length=max_run_length)
    detector = OnlineChangepointDetector(
        HAZARD,
        MultivariateT(dims=2, device="cpu"),
        max_run_length=max_run_length,
        backend=backend,
    )
    for t, posterior in enumerate(stream(detector, X)):
        keep = min(t + 2, max_run_length + 1)
        assert posterior.numel() == keep
        assert np.abs(posterior.numpy() - expected[:keep, t + 1]).max() < 1e-5
        assert np.all(expected[keep:, t + 1] == 0.0)


@pytest.mark.math
@pytest.mark.parametrize("max_run_length", [None, 1, 5, 20])
def test_univariate_matches_the_numpy_reference(max_run_length, backend):
    # In one dimension the Normal-Wishart reference with dof0 = 2 alpha and
    # W0 = 1 / (2 beta) is the Normal-Gamma model of StudentT.
    x = mean_shift(5, n=30).to(torch.float64)
    alpha, beta, kappa, mu = 0.7, 0.4, 2.0, 0.3
    expected = reference_mv_bocpd(
        x.numpy()[:, None],
        lam=40,
        dof0=2 * alpha,
        kappa0=kappa,
        mu0=np.array([mu]),
        W0=np.array([[1 / (2 * beta)]]),
        max_run_length=max_run_length,
    )
    detector = OnlineChangepointDetector(
        HAZARD,
        StudentT(alpha, beta, kappa, mu, device="cpu"),
        max_run_length=max_run_length,
        backend=backend,
    )
    for t, value in enumerate(x):
        posterior = detector.update(value).numpy()
        column = expected[:, t + 1]
        assert np.abs(posterior - column[: len(posterior)]).max() < 1e-5
        assert np.all(column[len(posterior) :] == 0.0)
        assert detector.map_run_length == column.argmax()


@pytest.mark.behavior
@pytest.mark.parametrize(
    "dims, backend",
    [
        (None, "torch"),
        pytest.param(None, "rust", marks=needs_rust),
        (3, "torch"),
        pytest.param(3, "rust", marks=needs_rust),
    ],
    ids=["univariate", "univariate-rust", "multivariate", "multivariate-rust"],
)
def test_agrees_with_the_batch_detector(dims, backend):
    # Same recursion. Both normalize only the active run lengths, so the
    # posteriors match bit for bit.
    data = mean_shift(2, dims=dims)
    make = (
        (lambda: StudentT(device="cpu"))
        if dims is None
        else (lambda: MultivariateT(dims=dims, device="cpu"))
    )
    R, map_run_lengths = online_changepoint_detection(
        data, HAZARD, make(), device="cpu", backend=backend
    )
    detector = OnlineChangepointDetector(HAZARD, make(), backend=backend)
    for t, x in enumerate(data):
        posterior = detector.update(x)
        assert torch.equal(posterior, R[: t + 2, t + 1])
        assert detector.map_run_length == int(map_run_lengths[t + 1])
    assert detector.t == len(data)
    lagged = changepoint_probabilities(R, lag=10)
    assert detector.changepoint_probability(10) == pytest.approx(
        float(lagged[len(data) - 10]), abs=1e-6
    )


@pytest.mark.behavior
def test_batch_posterior_is_contiguous_and_zero_below_the_diagonal(backend):
    data = mean_shift(6)
    R, _ = online_changepoint_detection(
        data, HAZARD, StudentT(device="cpu"), device="cpu", backend=backend
    )
    length = data.shape[0]
    assert R.is_contiguous()
    assert R.dtype == torch.float32
    assert R.shape == (length + 1, length + 1)
    # Run length r is impossible after t < r observations.
    assert torch.equal(torch.tril(R, diagonal=-1), torch.zeros_like(R))


@pytest.mark.behavior
def test_a_bound_above_the_stream_length_changes_nothing(backend):
    data = mean_shift(3)
    exact = OnlineChangepointDetector(HAZARD, StudentT(device="cpu"), backend=backend)
    bounded = OnlineChangepointDetector(
        HAZARD, StudentT(device="cpu"), max_run_length=len(data), backend=backend
    )
    for x in data:
        assert torch.equal(exact.update(x), bounded.update(x))


@pytest.mark.behavior
def test_bounded_memory_on_a_long_stream(backend):
    # 2 000 observations, bound 50: the posterior and every parameter vector
    # stay at 51 entries, and the change at 1 000 is still found.
    gen = torch.Generator().manual_seed(4)
    data = torch.cat(
        [torch.randn(1000, generator=gen), torch.randn(1000, generator=gen) + 3]
    )
    likelihood = StudentT(device="cpu")
    detector = OnlineChangepointDetector(
        partial(constant_hazard, 500, device="cpu"),
        likelihood,
        max_run_length=50,
        backend=backend,
    )
    starts = set()
    for x in data:
        posterior = detector.update(x)
        assert posterior.numel() <= 51
        assert posterior.sum().item() == pytest.approx(1.0, abs=1e-5)
        if detector.t > 10 and detector.changepoint_probability(10) > 0.5:
            starts.add(detector.t - 10)
    assert starts == {1000}
    if backend == "torch":  # the Rust backend keeps these vectors in Rust
        assert {
            name: getattr(likelihood, name).shape[0]
            for name in likelihood._run_length_state
        } == dict.fromkeys(likelihood._run_length_state, 51)


@pytest.mark.behavior
def test_rejected_observations_leave_the_state_alone(backend):
    detector = OnlineChangepointDetector(
        HAZARD, StudentT(device="cpu"), backend=backend
    )
    for x in [0.1, -0.3, 0.2]:
        detector.update(x)
    before = detector.run_length_posterior
    bad = [float("nan"), float("inf"), torch.randn(2), torch.tensor(1 + 1j)]
    for x in bad:
        with pytest.raises(ValueError):
            detector.update(x)
    assert detector.t == 3
    assert torch.equal(detector.run_length_posterior, before)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "dims, backend",
    [
        (None, "torch"),
        pytest.param(None, "rust", marks=needs_rust),
        (3, "torch"),
        pytest.param(3, "rust", marks=needs_rust),
    ],
    ids=["univariate", "univariate-rust", "multivariate", "multivariate-rust"],
)
def test_update_many_is_one_update_per_observation(dims, backend):
    def make():
        likelihood = (
            StudentT(device="cpu")
            if dims is None
            else MultivariateT(dims=dims, device="cpu")
        )
        return OnlineChangepointDetector(
            HAZARD, likelihood, max_run_length=20, backend=backend
        )

    data = mean_shift(7, n=40, dims=dims)
    one_by_one, batched = make(), make()
    expected = []
    for x in data:
        one_by_one.update(x)
        expected.append(one_by_one.map_run_length)
    # In two pieces, so that the second starts from a nonempty state.
    pieces = [batched.update_many(data[:30]), batched.update_many(data[30:])]
    map_run_lengths = torch.cat(pieces)
    assert map_run_lengths.dtype == torch.long
    assert map_run_lengths.tolist() == expected
    assert batched.t == one_by_one.t == len(data)
    assert torch.equal(batched.run_length_posterior, one_by_one.run_length_posterior)


@pytest.mark.behavior
def test_update_many_rejects_a_bad_series_as_a_whole(backend):
    detector = OnlineChangepointDetector(
        HAZARD, StudentT(device="cpu"), backend=backend
    )
    detector.update_many([0.1, -0.3, 0.2])
    before = detector.run_length_posterior
    bad = [
        [0.5, float("nan")],
        torch.zeros(0),
        torch.zeros(4, 2),
        torch.zeros(4).to(torch.complex64),
        torch.tensor(1.0),
    ]
    for data in bad:
        with pytest.raises(ValueError):
            detector.update_many(data)
    assert detector.t == 3
    assert torch.equal(detector.run_length_posterior, before)


@pytest.mark.behavior
def test_update_many_keeps_what_precedes_an_observation_the_model_rejects(backend):
    detector = OnlineChangepointDetector(HAZARD, Poisson(device="cpu"), backend=backend)
    detector.update_many([3, 4])
    with pytest.raises(ValueError, match="non-negative integer"):
        detector.update_many([5, 6, -1, 7])
    assert detector.t == 4
    expected = OnlineChangepointDetector(HAZARD, Poisson(device="cpu"), backend=backend)
    expected.update_many([3, 4, 5, 6])
    assert torch.equal(detector.run_length_posterior, expected.run_length_posterior)


@pytest.mark.behavior
def test_a_detector_pickled_by_an_earlier_version_continues():
    detector = OnlineChangepointDetector(HAZARD, StudentT(device="cpu"))
    detector.update_many([0.1, -0.3, 0.2])
    # The attributes that version 1.3.1 pickled.
    state = dict(vars(detector), _t=3, _posterior=detector.run_length_posterior)
    del state["_state"], state["backend"]
    loaded = OnlineChangepointDetector.__new__(OnlineChangepointDetector)
    loaded.__setstate__(pickle.loads(pickle.dumps(state)))
    assert loaded.t == 3
    assert torch.equal(loaded.update(0.4), detector.update(0.4))


@pytest.mark.behavior
def test_multivariate_observations_must_have_the_model_dimension(backend):
    detector = OnlineChangepointDetector(
        HAZARD, MultivariateT(dims=3, device="cpu"), backend=backend
    )
    for wrong in (torch.randn(2), 0.5, torch.randn(1, 3)):
        with pytest.raises(ValueError, match=r"shape \[3\]"):
            detector.update(wrong)
    detector.update(torch.randn(3))
    assert detector.t == 1
    one_dim = OnlineChangepointDetector(
        HAZARD, MultivariateT(dims=1, device="cpu"), backend=backend
    )
    one_dim.update(0.5)  # a scalar is taken as a length-1 vector
    one_dim.update(torch.tensor([0.25]))
    assert one_dim.t == 2


@pytest.mark.behavior
def test_changepoint_probability_range(backend):
    detector = OnlineChangepointDetector(
        HAZARD, StudentT(device="cpu"), max_run_length=5, backend=backend
    )
    with pytest.raises(ValueError, match="lag"):
        detector.changepoint_probability(1)  # nothing seen yet
    for x in range(10):
        detector.update(float(x))
    assert 0.0 <= detector.changepoint_probability(5) <= 1.0
    with pytest.raises(ValueError, match="lag"):
        detector.changepoint_probability(6)  # beyond the bound
    with pytest.raises(ValueError, match="lag"):
        detector.changepoint_probability(-1)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "bound, error",
    [(0, ValueError), (-3, ValueError), (2.5, TypeError), (True, TypeError)],
)
def test_invalid_bounds_are_rejected(bound, error, backend):
    with pytest.raises(error):
        OnlineChangepointDetector(
            HAZARD, StudentT(device="cpu"), max_run_length=bound, backend=backend
        )


class PdfOnlyLikelihood(BaseLikelihood):
    """A third-party likelihood with no ``_run_length_state``."""

    def pdf(self, data):
        return torch.zeros(self.t + 1)

    def update_theta(self, data, **kwargs):
        self.t += 1


@pytest.mark.behavior
def test_a_bound_needs_a_prunable_likelihood():
    with pytest.raises(ValueError, match="_run_length_state"):
        OnlineChangepointDetector(
            HAZARD, PdfOnlyLikelihood(device="cpu"), max_run_length=5
        )
    # Without a bound it works as before.
    detector = OnlineChangepointDetector(HAZARD, PdfOnlyLikelihood(device="cpu"))
    detector.update(1.0)
    detector.update(2.0)
    assert detector.t == 2
    with pytest.raises(NotImplementedError):
        PdfOnlyLikelihood(device="cpu").prune(1)
