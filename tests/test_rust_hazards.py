"""
``backend="rust"`` with a hazard that is not ``partial(constant_hazard, lam)``.

The extension takes such a hazard as a table of its values, which
``_rust_adapter._hazard_table`` evaluates in Python. The ``math`` tests
compare the detectors with a float64 NumPy recursion written from Adams &
MacKay (2007), algorithm 1, with the predictive of ``scipy.stats.t`` and a
hazard computed with ``scipy.stats.nbinom`` or by hand. The ``behavior`` tests
compare the two backends call by call, and pin when the hazard function is
called and what an invalid one raises.
"""

import threading
from functools import partial

import numpy as np
import pytest
import torch
from scipy import stats

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    _rust_backend,
    constant_hazard,
    negative_binomial_hazard,
    online_changepoint_detection,
    online_likelihoods,
)
from bayesian_changepoint_detection.torch import _rust_adapter
from benchmarks.workloads import make_data
from tests._backends import needs_rust

PRIOR = {"alpha": 0.1, "beta": 0.1, "kappa": 1.0, "mu": 0.0}
BOUND = 60
# Largest absolute difference of a posterior probability. The state of both
# backends is float32. Measured against the NumPy recursion: 1.7e-6. Measured
# between the backends: 2.4e-6.
TOLERANCE = 2e-5


def logistic(r):
    """A hazard that rises from 0.0001 to 0.05 around run length 60."""
    return 0.05 / (1 + torch.exp(-(r - 60) / 10))


class Clamped(partial):
    """A subclass of ``partial`` is called, not read as a constant hazard."""

    def __call__(self, r):
        return torch.clamp((r + 1) / 400, max=0.5)


# name -> (hazard function, the same hazard in float64 NumPy)
HAZARDS = {
    "negative-binomial": (
        partial(negative_binomial_hazard, 3, 0.02, device="cpu"),
        # The length is 3 plus a scipy negative binomial, and H(r) is
        # P(length = r + 1) / P(length >= r + 1).
        lambda r: stats.nbinom.pmf(r - 2, 3, 0.02) / stats.nbinom.sf(r - 3, 3, 0.02),
    ),
    # Every segment has length 3: H(0) = H(1) = 0 and H(2) = 1. Up to 1.3.1
    # the Torch backend read H(0) = 1 before the first observation.
    "fixed-length": (
        partial(negative_binomial_hazard, 3, 1.0, device="cpu"),
        lambda r: np.where(r >= 2, 1.0, 0.0),
    ),
    "geometric": (
        partial(negative_binomial_hazard, 1, 0.04, device="cpu"),
        lambda r: np.full(len(r), 0.04),
    ),
    "logistic": (logistic, lambda r: 0.05 / (1 + np.exp(-(r - 60) / 10))),
    "partial-subclass": (
        Clamped(constant_hazard, 50),
        lambda r: np.minimum((r + 1) / 400, 0.5),
    ),
    "lambda-constant": (
        lambda r: constant_hazard(80, r),
        lambda r: np.full(len(r), 1 / 80),
    ),
    "python-float": (lambda r: 0.02, lambda r: np.full(len(r), 0.02)),
    "numpy-array": (
        lambda r: 0.01 + 0.19 * np.minimum(r.numpy(), 399) / 399,
        lambda r: 0.01 + 0.19 * np.minimum(r, 399) / 399,
    ),
}


def series(n_obs=400):
    return make_data(n_obs, segment_length=100)[0]


def reference_bocpd(x, hazard, max_run_length=None):
    """Adams & MacKay (2007), algorithm 1, in float64 probabilities.

    The predictive of a run is the Student t of Murphy (2007), section 6.
    ``hazard[r]`` is ``H(r)``. With ``max_run_length`` each column is
    conditioned on a run length up to it.
    """
    n = len(x)
    R = np.zeros((n + 1, n + 1))
    R[0, 0] = 1.0
    mu = np.array([PRIOR["mu"]])
    kappa = np.array([PRIOR["kappa"]])
    alpha = np.array([PRIOR["alpha"]])
    beta = np.array([PRIOR["beta"]])
    for t, value in enumerate(x):
        k = len(mu)
        scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
        joint = R[:k, t] * stats.t.pdf(value, 2 * alpha, loc=mu, scale=scale)
        R[1 : k + 1, t + 1] = joint * (1 - hazard[:k])
        R[0, t + 1] = np.sum(joint * hazard[:k])
        if max_run_length is not None:
            R[max_run_length + 1 :, t + 1] = 0.0
        R[:, t + 1] /= R[:, t + 1].sum()
        residual = kappa * (value - mu) ** 2 / (2 * (kappa + 1))
        beta = np.append(PRIOR["beta"], beta + residual)
        mu = np.append(PRIOR["mu"], (kappa * mu + value) / (kappa + 1))
        kappa = np.append(PRIOR["kappa"], kappa + 1)
        alpha = np.append(PRIOR["alpha"], alpha + 0.5)
        if max_run_length is not None:
            keep = max_run_length + 1
            mu, kappa, alpha, beta = mu[:keep], kappa[:keep], alpha[:keep], beta[:keep]
    return R


def student_t():
    return online_likelihoods.StudentT(**PRIOR, device="cpu")


def batch(hazard_function, data, backend="rust"):
    return online_changepoint_detection(
        data, hazard_function, student_t(), backend=backend
    )


def streaming(hazard_function, backend="rust", **kwargs):
    return OnlineChangepointDetector(
        hazard_function, student_t(), backend=backend, **kwargs
    )


# --- against the NumPy recursion ---------------------------------------------


@needs_rust
@pytest.mark.math
@pytest.mark.parametrize("name", HAZARDS)
def test_the_batch_detector_agrees_with_a_numpy_recursion(name):
    hazard_function, in_numpy = HAZARDS[name]
    data = series()
    expected = reference_bocpd(data, in_numpy(np.arange(len(data))))
    R, map_run_lengths = batch(hazard_function, data)
    assert np.abs(R.numpy() - expected).max() <= TOLERANCE
    assert np.array_equal(map_run_lengths.numpy(), expected.argmax(axis=0))


@needs_rust
@pytest.mark.math
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
@pytest.mark.parametrize("name", HAZARDS)
def test_the_streaming_detector_agrees_with_a_numpy_recursion(name, bounded):
    hazard_function, in_numpy = HAZARDS[name]
    data = series()
    bound = BOUND if bounded else None
    expected = reference_bocpd(data, in_numpy(np.arange(len(data))), bound)
    detector = streaming(hazard_function, max_run_length=bound)
    for t, x in enumerate(data):
        posterior = detector.update(float(x)).numpy()
        column = expected[: len(posterior), t + 1]
        assert np.abs(posterior - column).max() <= TOLERANCE
        assert expected[len(posterior) :, t + 1].sum() == 0
        assert detector.map_run_length == column.argmax()


# --- against Torch -----------------------------------------------------------


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("name", HAZARDS)
def test_the_batch_detector_agrees_with_torch(name):
    hazard_function, _ = HAZARDS[name]
    data = series()
    expected, expected_map = batch(hazard_function, data, backend="torch")
    R, map_run_lengths = batch(hazard_function, data)
    assert R.shape == expected.shape
    assert R.dtype == expected.dtype
    assert (R - expected).abs().max().item() <= TOLERANCE
    assert torch.equal(map_run_lengths, expected_map)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
@pytest.mark.parametrize("name", HAZARDS)
def test_the_streaming_detector_agrees_with_torch(name, bounded):
    hazard_function, _ = HAZARDS[name]
    bound = BOUND if bounded else None
    on_torch, on_rust = (
        streaming(hazard_function, backend=backend, max_run_length=bound)
        for backend in ("torch", "rust")
    )
    for x in torch.tensor(series()):
        expected, actual = on_torch.update(x), on_rust.update(x)
        assert actual.shape == expected.shape
        assert (actual - expected).abs().max().item() <= TOLERANCE
        assert on_rust.map_run_length == on_torch.map_run_length


@needs_rust
@pytest.mark.behavior
def test_a_stream_past_the_first_table_agrees_with_torch():
    # 2,500 observations need the tables of 1,024, 2,048 and 4,096 values.
    hazard_function, _ = HAZARDS["negative-binomial"]
    data = torch.tensor(make_data(2500, segment_length=250)[0])
    on_torch, on_rust = (
        streaming(hazard_function, backend=backend) for backend in ("torch", "rust")
    )
    for x in data:
        expected, actual = on_torch.update(x), on_rust.update(x)
        assert (actual - expected).abs().max().item() <= TOLERANCE
        assert on_rust.map_run_length == on_torch.map_run_length


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("bound", [None, 5, 37, 200])
@pytest.mark.parametrize("chunk", [1, 7, 400])
def test_the_table_grows_to_what_the_batch_detector_reads(bound, chunk, monkeypatch):
    # With a first table of 4 values the stream extends it many times. Every
    # posterior must be the one of a detector whose first table is 1,024.
    hazard_function, _ = HAZARDS["logistic"]
    data = torch.tensor(series())
    whole = streaming(hazard_function, max_run_length=bound)
    monkeypatch.setattr(_rust_adapter, "_HAZARD_BLOCK", 4)
    grown = streaming(hazard_function, max_run_length=bound)
    for start in range(0, len(data), chunk):
        block = data[start : start + chunk]
        assert torch.equal(grown.update_many(block), whole.update_many(block))
        assert torch.equal(grown.run_length_posterior, whole.run_length_posterior)
    if bound is None:
        R, _ = batch(hazard_function, data)
        assert torch.equal(grown.run_length_posterior, R[:, -1])


@needs_rust
@pytest.mark.behavior
def test_a_constant_table_is_the_constant_hazard():
    data = series()
    R, map_run_lengths = batch(partial(constant_hazard, 80, device="cpu"), data)
    from_table, from_table_map = batch(lambda r: constant_hazard(80, r), data)
    # The table holds the float32 value of 1 / 80.
    assert (from_table - R).abs().max().item() <= 1e-6
    assert torch.equal(from_table_map, map_run_lengths)


# --- when the hazard function is called --------------------------------------


class Counted:
    """A hazard that records the run lengths of each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, r):
        self.calls.append((r[0].item(), r[-1].item(), r.dtype, r.device.type))
        return torch.full_like(r, 0.02)


@needs_rust
@pytest.mark.behavior
def test_the_batch_detector_calls_the_hazard_once():
    counted = Counted()
    batch(counted, series(300))
    assert counted.calls == [(0, 299, torch.float32, "cpu")]


@needs_rust
@pytest.mark.behavior
def test_a_stream_calls_the_hazard_when_the_table_ends():
    counted = Counted()
    detector = streaming(counted)
    assert [call[:2] for call in counted.calls] == [(0, 1023)]
    detector.update_many(torch.zeros(1024))
    assert len(counted.calls) == 1
    detector.update(0.0)
    assert [call[:2] for call in counted.calls] == [(0, 1023), (0, 2047)]
    detector.update_many(torch.zeros(5000))
    assert [call[:2] for call in counted.calls][2:] == [(0, 6024)]


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize(("bound", "first"), [(50, 50), (1023, 1023), (3000, 1023)])
def test_a_bound_ends_the_table(bound, first):
    counted = Counted()
    detector = streaming(counted, max_run_length=bound)
    assert [call[:2] for call in counted.calls] == [(0, first)]
    detector.update_many(torch.zeros(4000))
    assert counted.calls[-1][:2] == (0, bound)
    calls = len(counted.calls)
    detector.update_many(torch.zeros(4000))
    assert len(counted.calls) == calls


# --- hazards that are no hazard ----------------------------------------------


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("value", [1.5, -0.1, float("nan"), float("inf")])
def test_a_value_that_is_no_probability_names_its_run_length(value):
    def broken(r):
        return torch.where(r == 3, value, 0.1)

    message = "hazard at run length 3 must be a probability"
    with pytest.raises(ValueError, match=message):
        batch(broken, torch.zeros(4))
    # Three observations read the run lengths 0, 1 and 2 only.
    batch(broken, torch.zeros(3))

    detector = streaming(broken)
    detector.update_many([0.1, 0.2, 0.3])
    before = detector.run_length_posterior
    with pytest.raises(ValueError, match=message):
        detector.update(0.4)
    assert detector.t == 3
    assert torch.equal(detector.run_length_posterior, before)
    with pytest.raises(ValueError, match=message):
        streaming(broken, max_run_length=5)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize(
    "hazard_function",
    [
        lambda r: torch.full((len(r) + 1,), 0.1),
        lambda r: torch.full((len(r), 2), 0.1),
        lambda r: torch.full((2,), 0.1),
    ],
)
def test_a_hazard_of_another_shape_is_rejected(hazard_function):
    with pytest.raises(ValueError, match="one probability per run length"):
        batch(hazard_function, torch.zeros(5))
    with pytest.raises(ValueError, match="one probability per run length"):
        streaming(hazard_function)


@pytest.mark.behavior
def test_an_error_of_the_hazard_function_is_raised(backend):
    def failing(r):
        raise KeyError("no hazard")

    with pytest.raises(KeyError, match="no hazard"):
        batch(failing, torch.zeros(5), backend=backend)
    with pytest.raises(KeyError, match="no hazard"):
        streaming(failing, backend=backend).update(0.1)


@needs_rust
@pytest.mark.behavior
def test_a_hazard_with_a_gradient_is_read():
    scale = torch.tensor(0.02, requires_grad=True)
    R, _ = batch(lambda r: scale * torch.ones_like(r), series(100))
    expected, _ = batch(lambda r: 0.02, series(100))
    assert torch.equal(R, expected)
    assert not R.requires_grad


# --- the extension -----------------------------------------------------------


@needs_rust
@pytest.mark.behavior
def test_the_extension_reports_a_table_that_ends_too_early():
    native = _rust_backend._load_extension()
    likelihood = ("student_t", 0.1, 0.1, 1.0, 0.0)
    out = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="no value at run length 2"):
        native.online_changepoint_detection(
            np.zeros((3, 1)), out, np.full(2, 0.1), likelihood
        )
    detector = native.OnlineDetector(np.full(1, 0.1), likelihood, 8)
    detector.update(0.1)
    with pytest.raises(ValueError, match="no value at run length 1"):
        detector.update(0.2)
    assert detector.t == 1
    detector.extend_hazard(np.full(1, 0.1))
    detector.update(0.2)
    assert detector.t == 2


@needs_rust
@pytest.mark.behavior
def test_the_extension_reads_one_value_as_a_table():
    native = _rust_backend._load_extension()
    likelihood = ("student_t", 0.1, 0.1, 1.0, 0.0)
    # np.full(1, 40.0) also converts to the float 40, which would be lam.
    with pytest.raises(ValueError, match="hazard at run length 0"):
        native.OnlineDetector(np.full(1, 40.0), likelihood)
    constant = native.OnlineDetector(40.0, likelihood)
    with pytest.raises(ValueError, match="takes no table"):
        constant.extend_hazard(np.full(1, 0.1))


@needs_rust
@pytest.mark.behavior
def test_a_second_thread_cannot_extend_the_table(monkeypatch):
    # Both threads would append the values of the same run lengths.
    monkeypatch.setattr(_rust_adapter, "_HAZARD_BLOCK", 4)
    inside, release = threading.Event(), threading.Event()

    def slow(r):
        if len(r) > 4:
            inside.set()
            release.wait(10)
        return (r + 1) / 400

    data = torch.tensor(series(100))
    detector = streaming(slow)
    detector.update_many(data[:4])
    first = threading.Thread(target=detector.update, args=(data[4],))
    first.start()
    assert inside.wait(10)
    with pytest.raises(RuntimeError, match="in use by another thread"):
        detector.update(data[4])
    release.set()
    first.join()
    detector.update_many(data[5:])
    alone = streaming(lambda r: (r + 1) / 400)
    alone.update_many(data)
    assert torch.equal(detector.run_length_posterior, alone.run_length_posterior)


@pytest.mark.behavior
@pytest.mark.parametrize("hazard_function", [250.0, np.float64(250), None])
def test_a_hazard_that_is_no_function_is_rejected(hazard_function, backend):
    with pytest.raises(TypeError, match="not callable"):
        batch(hazard_function, torch.zeros(5), backend=backend)
    with pytest.raises(TypeError, match="not callable"):
        streaming(hazard_function, backend=backend).update(0.1)


@needs_rust
@pytest.mark.behavior
def test_a_bounded_detector_checks_its_first_table_when_created():
    def broken(r):
        return torch.where(r == 40, 1.5, 0.1)

    with pytest.raises(ValueError, match="hazard at run length 40"):
        streaming(broken, max_run_length=100)
    streaming(broken, max_run_length=39).update_many(torch.zeros(60))
    detector = streaming(broken)
    detector.update_many(torch.zeros(40))
    with pytest.raises(ValueError, match="hazard at run length 40"):
        detector.update(0.0)
