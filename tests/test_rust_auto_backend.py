"""
``backend="auto"``: the Rust backend for a call that the extension supports,
and the Torch backend for any other call.

Each test runs one call with ``"auto"`` and with the backend that ``"auto"``
must choose, and compares the results bit by bit. The backends differ by
rounding, so equal results show which one ran. The tests of a fallback also
run without the extension, where ``"auto"`` is always Torch.
"""

import warnings
from functools import partial

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    _rust_backend,
    const_prior,
    constant_hazard,
    offline_changepoint_detection,
    offline_changepoint_marginals,
    offline_likelihoods,
    online_changepoint_detection,
    online_likelihoods,
    resolve_backend,
    viterbi_changepoints,
)
from bayesian_changepoint_detection.torch import _rust_adapter
from benchmarks.workloads import make_data
from tests._backends import needs_rust

pytestmark = pytest.mark.behavior

T = 120
SERIES = torch.tensor(make_data(T)[0])
ROWS = torch.tensor(make_data(T, dims=2)[0])


class OfflineSubclass(offline_likelihoods.StudentT):
    """Computes what its parent computes. The extension cannot know that."""


class OnlineSubclass(online_likelihoods.StudentT):
    """Computes what its parent computes. The extension cannot know that."""


def _offline(function):
    def run(data, likelihood, backend, **arguments):
        prior = partial(const_prior, p=1 / (len(data) + 1))
        result = function(data, prior, likelihood(), backend=backend, **arguments)
        return result if isinstance(result, tuple) else (result,)

    return run


def _online(function):
    def run(data, likelihood, backend, hazard=None, **arguments):
        hazard = hazard or partial(constant_hazard, 50)
        return function(data, hazard, likelihood(), backend=backend, **arguments)

    return run


def _streaming(data, likelihood, backend, hazard=None, **arguments):
    detector = OnlineChangepointDetector(
        hazard or partial(constant_hazard, 50),
        likelihood(),
        backend=backend,
        **arguments,
    )
    map_run_lengths = detector.update_many(data)
    return map_run_lengths, detector.run_length_posterior


OFFLINE = {
    "table": _offline(offline_changepoint_detection),
    "marginals": _offline(offline_changepoint_marginals),
}
ONLINE = {
    "online": _online(online_changepoint_detection),
    "viterbi": _online(viterbi_changepoints),
    "streaming": _streaming,
}
# name -> (run, a supported likelihood, a subclass of it)
ENTRY_POINTS = {
    **{
        name: (run, offline_likelihoods.StudentT, OfflineSubclass)
        for name, run in OFFLINE.items()
    },
    **{
        name: (run, partial(online_likelihoods.StudentT, device="cpu"), OnlineSubclass)
        for name, run in ONLINE.items()
    },
}


def assert_same(results, expected):
    assert len(results) == len(expected)
    for result, reference in zip(results, expected):
        assert result.dtype == reference.dtype
        assert torch.equal(result, reference)


def differ(results, expected):
    return any(
        not torch.equal(result, reference)
        for result, reference in zip(results, expected)
    )


@needs_rust
@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_auto_runs_rust_for_a_call_that_rust_supports(name):
    run, likelihood, _ = ENTRY_POINTS[name]
    results = run(SERIES, likelihood, "auto")
    assert_same(results, run(SERIES, likelihood, "rust"))
    # Equal results would show nothing if the backends agreed on this series.
    assert differ(results, run(SERIES, likelihood, "torch")) or name == "viterbi"


@needs_rust
def test_auto_calls_the_extension_for_the_best_path(monkeypatch):
    # Both backends return the same path, so the results cannot show it.
    calls = []
    run_in_rust = _rust_adapter.viterbi_changepoints

    def spy(data, model):
        calls.append(model)
        return run_in_rust(data, model)

    monkeypatch.setattr(_rust_adapter, "viterbi_changepoints", spy)
    ONLINE["viterbi"](
        SERIES, partial(online_likelihoods.StudentT, device="cpu"), "auto"
    )
    assert len(calls) == 1


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_auto_runs_torch_for_a_subclass_of_a_likelihood(name):
    run, _, subclass = ENTRY_POINTS[name]
    assert_same(run(SERIES, subclass, "auto"), run(SERIES, subclass, "torch"))


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_auto_runs_torch_without_the_extension(name, monkeypatch):
    run, likelihood, _ = ENTRY_POINTS[name]
    expected = run(SERIES, likelihood, "torch")
    monkeypatch.setattr(_rust_backend, "_native", None)
    assert_same(run(SERIES, likelihood, "auto"), expected)


def test_auto_runs_torch_for_a_finite_truncate():
    run = OFFLINE["table"]
    with pytest.warns(DeprecationWarning, match="truncate"):
        results = run(SERIES, offline_likelihoods.StudentT, "auto", truncate=-20.0)
    with pytest.warns(DeprecationWarning, match="truncate"):
        expected = run(SERIES, offline_likelihoods.StudentT, "torch", truncate=-20.0)
    assert_same(results, expected)


@pytest.mark.parametrize("name", OFFLINE)
def test_auto_runs_torch_for_data_that_require_a_gradient(name):
    run = OFFLINE[name]
    data = SERIES.clone().requires_grad_()
    results = run(data, offline_likelihoods.StudentT, "auto")
    assert all(result.requires_grad for result in results)
    assert_same(results, run(data, offline_likelihoods.StudentT, "torch"))


@pytest.mark.parametrize("name", OFFLINE)
@pytest.mark.parametrize(
    "likelihood",
    [
        # Torch broadcasts a mean per dimension and reads both halves of Psi0.
        partial(offline_likelihoods.StudentT, mu0=torch.zeros(2)),
        partial(offline_likelihoods.NormalKnownVariance, mu0=torch.zeros(2)),
        partial(offline_likelihoods.StudentT, mu0=np.zeros(2)),
        partial(
            offline_likelihoods.MultivariateT,
            Psi0=torch.tensor([[2.0, 0.5], [0.4, 2.0]], dtype=torch.float64),
        ),
    ],
    ids=["student-t-mu0", "normal-mu0", "numpy-mu0", "asymmetric-psi0"],
)
def test_auto_runs_torch_for_parameters_that_rust_cannot_hold(name, likelihood):
    run = OFFLINE[name]
    assert_same(run(ROWS, likelihood, "auto"), run(ROWS, likelihood, "torch"))
    assert resolve_backend(ROWS, likelihood()) == "torch"


@pytest.mark.parametrize("name", OFFLINE)
def test_auto_runs_torch_for_a_parameter_that_requires_a_gradient(name):
    mu0 = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    likelihood = partial(offline_likelihoods.StudentT, mu0=mu0)
    results = OFFLINE[name](SERIES, likelihood, "auto")
    results[0].sum().backward()
    assert torch.isfinite(mu0.grad)
    assert resolve_backend(SERIES, likelihood()) == "torch"


@needs_rust
@pytest.mark.parametrize("name", OFFLINE)
def test_rust_rejects_a_parameter_that_requires_a_gradient(name):
    mu0 = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    likelihood = partial(offline_likelihoods.StudentT, mu0=mu0)
    with pytest.raises(ValueError, match="does not compute gradients"):
        OFFLINE[name](SERIES, likelihood, "rust")


@needs_rust
@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_rust_still_rejects_what_auto_runs_on_torch(name):
    run, _, subclass = ENTRY_POINTS[name]
    with pytest.raises(ValueError, match='backend="rust" supports'):
        run(SERIES, subclass, "rust")


@needs_rust
@pytest.mark.parametrize("name", ONLINE)
def test_a_hazard_outside_the_unit_interval_raises_with_auto(name):
    # Torch does not check the hazard, so a fallback would return a result.
    run = ONLINE[name]
    likelihood = partial(online_likelihoods.StudentT, device="cpu")
    with pytest.raises(ValueError, match="hazard"):
        run(SERIES, likelihood, "auto", hazard=lambda run_lengths: 1.5)


@needs_rust
@pytest.mark.parametrize("name", ONLINE)
def test_an_observation_that_is_no_count_raises_with_auto(name):
    # Torch scores it with the gamma function, so a fallback would not raise.
    run = ONLINE[name]
    likelihood = partial(online_likelihoods.Poisson, device="cpu")
    counts = torch.tensor([3.0, 4.0, 2.5, 3.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="count"):
        run(counts, likelihood, "auto")


@needs_rust
@pytest.mark.parametrize("name", OFFLINE)
def test_an_invalid_prior_raises_with_auto(name):
    # Torch does not check the prior, so a fallback would not raise this.
    likelihood = partial(offline_likelihoods.StudentT, alpha0=0.0)
    with pytest.raises(ValueError, match="alpha"):
        OFFLINE[name](SERIES, likelihood, "auto")


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_data_that_no_backend_takes_raise_with_auto(name):
    run, likelihood, _ = ENTRY_POINTS[name]
    data = SERIES.clone()
    data[7] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        run(data, likelihood, "auto")


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_an_unknown_backend_is_rejected(name):
    run, likelihood, _ = ENTRY_POINTS[name]
    with pytest.raises(ValueError, match="backend must be one of"):
        run(SERIES, likelihood, "automatic")


@needs_rust
def test_resolve_backend_names_rust_for_a_supported_call():
    assert resolve_backend(SERIES, offline_likelihoods.StudentT()) == "rust"
    assert resolve_backend(ROWS, offline_likelihoods.MultivariateT()) == "rust"
    assert resolve_backend(SERIES, online_likelihoods.Poisson(device="cpu")) == "rust"


def test_resolve_backend_names_torch_for_any_other_call(monkeypatch):
    assert resolve_backend(SERIES, OfflineSubclass()) == "torch"
    assert resolve_backend(SERIES, OnlineSubclass(device="cpu")) == "torch"
    likelihood = offline_likelihoods.StudentT()
    assert resolve_backend(SERIES, likelihood, truncate=-20.0) == "torch"
    assert resolve_backend(SERIES.clone().requires_grad_(), likelihood) == "torch"
    monkeypatch.setattr(_rust_backend, "_native", None)
    assert resolve_backend(SERIES, likelihood) == "torch"
    assert resolve_backend(SERIES, online_likelihoods.StudentT(device="cpu")) == "torch"


def test_resolve_backend_reads_the_likelihood_and_does_not_warn():
    likelihood = online_likelihoods.StudentT(device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_backend(SERIES, likelihood)
        resolve_backend(SERIES, offline_likelihoods.StudentT(), truncate=-20.0)
    # The likelihood is still new: a detector accepts it.
    assert likelihood.t == 0
    online_changepoint_detection(SERIES, partial(constant_hazard, 50), likelihood)


@pytest.mark.parametrize(
    "likelihood",
    [
        offline_likelihoods.StudentT,
        OfflineSubclass,
        partial(online_likelihoods.StudentT, device="cpu"),
    ],
    ids=["offline", "subclass", "online"],
)
def test_resolve_backend_rejects_data_that_no_backend_takes(likelihood, monkeypatch):
    with pytest.raises(ValueError, match="at least one observation"):
        resolve_backend(torch.zeros(0), likelihood())
    monkeypatch.setattr(_rust_backend, "_native", None)
    with pytest.raises(ValueError, match="at least one observation"):
        resolve_backend(torch.zeros(0), likelihood())


def test_a_detector_names_the_backend_that_runs_it(monkeypatch):
    hazard = partial(constant_hazard, 50)
    subclass = OnlineChangepointDetector(hazard, OnlineSubclass(), backend="auto")
    assert subclass.backend == "torch"
    default = OnlineChangepointDetector(hazard, online_likelihoods.StudentT())
    assert default.backend == "torch"
    monkeypatch.setattr(_rust_backend, "_native", None)
    missing = OnlineChangepointDetector(
        hazard, online_likelihoods.StudentT(), backend="auto"
    )
    assert missing.backend == "torch"


@needs_rust
def test_a_detector_names_rust_when_auto_chose_it():
    detector = OnlineChangepointDetector(
        partial(constant_hazard, 50), online_likelihoods.StudentT(), backend="auto"
    )
    assert detector.backend == "rust"
