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
import signal
import sys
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
from benchmarks.workloads import make_data, offline_starts
from tests._backends import needs_rust
from tests.test_offline_transition_rows import _jumps

# Largest difference of a log value between the backends, measured on the
# series below: 3.4e-12 on the benchmark series, 9.2e-9 with level shifts of
# 300 standard deviations (in P, where the prefix sums of both backends lose
# digits), and 1.6e-12 at an offset of 1e10.
TOLERANCE = {"benchmark-1000": 1e-10, "jumps-450": 1e-7, "offset-1e10": 1e-10}

PRIORS = {
    "const": lambda n: partial(const_prior, p=1.0 / (n + 1)),
    "geometric": lambda n: partial(geometric_prior, p=0.02),
    "negative_binomial": lambda n: partial(negative_binomial_prior, k=2, p=0.05),
}

# name -> (data, keyword arguments of offline_likelihoods.StudentT)
SERIES = {
    "benchmark-1000": lambda: (torch.as_tensor(make_data(1000)[0]), {}),
    "jumps-450": lambda: (_jumps(450, seed=1), {}),
    "offset-1e10": lambda: (
        torch.as_tensor(make_data(400)[0]) + 1e10,
        {"mu0": 1e10, "alpha0": 1.5, "beta0": 0.7, "kappa0": 2.5},
    ),
}


def student_t(**prior):
    return offline_likelihoods.StudentT(device="cpu", **prior)


def both_backends(function, data, prior, **likelihood):
    return [
        function(data, prior, student_t(**likelihood), backend=backend)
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
        offline_changepoint_detection, data, prior, **likelihood
    )
    for expected, actual in zip(torch_tables, rust_tables):
        difference = log_difference(expected, actual)
        assert difference <= TOLERANCE[name], difference
    Pcp, Pcp_rust = torch_tables[2], rust_tables[2]
    np.testing.assert_allclose(
        Pcp_rust.exp().sum(0).numpy(), Pcp.exp().sum(0).numpy(), rtol=0, atol=1e-10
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
        offline_changepoint_marginals, data, prior, **likelihood
    )
    difference = log_difference(expected, actual)
    assert difference <= TOLERANCE[name], difference
    assert offline_starts(actual.exp()) == offline_starts(expected.exp())


@needs_rust
@pytest.mark.behavior
def test_the_table_keeps_the_entries_below_the_float64_range():
    # The test above compares them with Torch. This one checks that the
    # series has them, and that the row products did not lose them: the
    # reference is the log-space loop of Torch, which takes no product.
    n = 450
    data, prior = _jumps(n, seed=1), PRIORS["const"](n)
    _, _, Pcp = offline_changepoint_detection(data, prior, student_t(), backend="rust")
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
def test_the_likelihood_and_the_data_are_only_read():
    data = torch.as_tensor(make_data(60)[0])
    before = data.clone()
    likelihood = student_t()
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


UNSUPPORTED = {
    "multivariate": lambda: offline_likelihoods.MultivariateT(dims=1, device="cpu"),
    "poisson": lambda: offline_likelihoods.Poisson(device="cpu"),
    "subclass": lambda: CustomStudentT(device="cpu"),
    "online": lambda: online_likelihoods.StudentT(device="cpu"),
}


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
@pytest.mark.parametrize("case", UNSUPPORTED)
def test_an_unsupported_likelihood_names_what_is_supported(case, run):
    # Rejected before the extension is loaded, so this runs without it.
    with pytest.raises(ValueError, match=r"offline_likelihoods\.StudentT, got"):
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
@pytest.mark.parametrize("run", [table, marginals])
def test_multivariate_data_and_gradients_are_rejected(run):
    prior = PRIORS["const"](6)
    with pytest.raises(ValueError, match="supports univariate data"):
        run(torch.zeros(6, 2), prior, student_t())
    with pytest.raises(ValueError, match="does not compute gradients"):
        run(torch.zeros(6, dtype=torch.float64, requires_grad=True), prior, student_t())


@pytest.mark.behavior
@pytest.mark.parametrize("run", [table, marginals])
def test_a_missing_extension_says_how_to_build_it(run, monkeypatch):
    # None makes the import system raise ModuleNotFoundError for this name.
    monkeypatch.setitem(sys.modules, "bayesian_changepoint_rust", None)
    with pytest.raises(ImportError, match=r"pip install \./rust/bcp-py"):
        run(torch.zeros(5), PRIORS["const"](5), student_t())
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


# --- the native call and the interpreter --------------------------------------


def native_marginals(n):
    """A call that stays in the extension for ``O(n^2)`` operations."""
    extension = _rust_backend._load_extension()
    log_prior = np.full(n, -math.log(n + 1))
    return extension.offline_changepoint_marginals(
        np.zeros(n), log_prior, 1.0, 1.0, 1.0, 0.0
    )


@needs_rust
@pytest.mark.behavior
def test_the_extension_rejects_tables_of_another_shape_or_order():
    extension = _rust_backend._load_extension()
    data, log_prior = np.zeros(4), np.full(4, math.log(0.2))
    Q, P, Pcp = np.empty(4), np.empty((4, 4)), np.empty((3, 3))
    extension.offline_changepoint_detection(data, log_prior, Q, P, Pcp, 1, 1, 1, 0)
    with pytest.raises(ValueError, match="C-contiguous with shapes"):
        extension.offline_changepoint_detection(
            data, log_prior, Q, P, np.empty((4, 4)), 1, 1, 1, 0
        )
    # Rows of a Fortran-ordered table would be written as its columns.
    with pytest.raises(ValueError, match="C-contiguous with shapes"):
        extension.offline_changepoint_detection(
            data, log_prior, Q, np.empty((4, 4), order="F"), Pcp, 1, 1, 1, 0
        )
    with pytest.raises(ValueError, match="covers 2 segment lengths"):
        extension.offline_changepoint_marginals(data, log_prior[:2], 1, 1, 1, 0)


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
