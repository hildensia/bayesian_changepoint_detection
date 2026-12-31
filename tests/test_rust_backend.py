"""
``backend="rust"``: agreement with the Torch backend, errors, and packaging.

The other online tests run once per backend through the ``backend`` fixture.
This file holds what concerns the Rust backend alone. ``cargo test`` proves
the kernel against scipy, an enumeration and NumPy references. Here the
``behavior`` tests compare the two backends, call by call, on the benchmark
series and on the edge cases of ``libbcpd/core/tests/fixtures``. The ``math``
tests compare with a float64 NumPy recursion on series whose densities
leave the float32 range. ``tests/test_online_underflow.py`` does the same
for the Torch backend.
"""

import signal
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    _rust_backend,
    changepoint_probabilities,
    constant_hazard,
    get_map_changepoints,
    negative_binomial_hazard,
    offline_likelihoods,
    online_changepoint_detection,
    online_likelihoods,
    viterbi_changepoints,
)
from benchmarks.workloads import make_data
from tests._backends import needs_rust
from tests._reference_bocpd import reference_mv_bocpd

FIXTURES = Path(__file__).parent.parent / "libbcpd" / "core" / "tests" / "fixtures"

# Largest absolute difference of a posterior probability between the backends,
# by dtype of the input. The state is float32 on both sides either way.
# Measured on the series below: 1.3e-5 and 1.7e-5.
TOLERANCE = {torch.float64: 5e-5, torch.float32: 5e-5}
# On `underflow` with the bound, the retained mass that both backends divide
# by is small. Measured: 6.4e-5.
UNDERFLOW_TOLERANCE = 2e-4


def tolerance(name, dtype):
    return UNDERFLOW_TOLERANCE if name == "underflow" else TOLERANCE[dtype]


def fixture(name):
    """A fixture file of the Rust crate as ``{key: float64 array}``."""
    lines = (FIXTURES / f"{name}.txt").read_text().splitlines()
    rows = (line.split() for line in lines if not line.startswith("#"))
    return {key: np.array(values, dtype=float) for key, *values in rows}


def from_fixture(name):
    f = fixture(name)
    prior = {key: f[key].item() for key in ("alpha", "beta", "kappa", "mu")}
    return f["data"], f["lam"].item(), prior, int(f["max_run_length"].item())


def from_benchmark(n_obs, lam, segment_length=None):
    data, _ = make_data(n_obs, segment_length=segment_length)
    prior = {"alpha": 0.1, "beta": 0.1, "kappa": 1.0, "mu": 0.0}
    return data, lam, prior, 300


# name -> (data, lam, prior, max_run_length)
SERIES = {
    "benchmark-online-1000": lambda: from_benchmark(1000, 250),
    "benchmark-streaming-2000": lambda: from_benchmark(2000, 250, segment_length=250),
    "fixture-benchmark-250": lambda: from_fixture("torch_benchmark_250"),
    "offset-1e10": lambda: from_fixture("torch_offset_1e10"),
    "length-1": lambda: from_fixture("torch_length_1"),
    "constant": lambda: from_fixture("torch_constant"),
    "underflow": lambda: from_fixture("torch_underflow"),
}


def hazard(lam):
    return partial(constant_hazard, lam, device="cpu")


def both_backends(data, lam, prior):
    return [
        online_changepoint_detection(
            data,
            hazard(lam),
            online_likelihoods.StudentT(**prior, device="cpu"),
            backend=backend,
        )
        for backend in ("torch", "rust")
    ]


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("name", SERIES)
def test_batch_agrees_with_torch(name, dtype):
    values, lam, prior, _ = SERIES[name]()
    data = torch.tensor(values, dtype=dtype)
    (R, map_run_lengths), (R_rust, map_rust) = both_backends(data, lam, prior)

    for expected, actual in [(R, R_rust), (map_run_lengths, map_rust)]:
        assert type(actual) is torch.Tensor
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert actual.device == expected.device
        assert actual.is_contiguous()
    difference = (R - R_rust).abs().max().item()
    assert difference <= tolerance(name, dtype), difference
    # Exactly zero where the run length is impossible.
    assert torch.equal(torch.tril(R_rust, diagonal=-1), torch.zeros_like(R_rust))
    assert torch.equal(map_rust, map_run_lengths)
    assert torch.equal(map_rust, torch.argmax(R_rust, dim=0))
    for separation in (0, 5):
        assert torch.equal(
            get_map_changepoints(R_rust, min_separation=separation),
            get_map_changepoints(R, min_separation=separation),
        )
    lag = min(10, len(data))
    assert torch.allclose(
        changepoint_probabilities(R_rust, lag),
        changepoint_probabilities(R, lag),
        rtol=0,
        atol=tolerance(name, dtype),
    )


@needs_rust
@pytest.mark.behavior
def test_a_long_segment_agrees_with_torch_to_float32_rounding():
    # The rounding grows with the run length, here up to 1250. Measured 7.5e-5,
    # most of it in Torch (benchmarks/rust_backend.py agreement).
    values, lam, prior, _ = from_benchmark(5000, 1250)
    (R, map_run_lengths), (R_rust, map_rust) = both_backends(
        torch.tensor(values), lam, prior
    )
    assert R_rust.sub_(R).abs_().max().item() <= 2e-4
    assert torch.equal(map_rust, map_run_lengths)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
@pytest.mark.parametrize("name", SERIES)
def test_streaming_agrees_with_torch(name, bounded, dtype):
    values, lam, prior, bound = SERIES[name]()
    data = torch.tensor(values, dtype=dtype)
    on_torch, on_rust = (
        OnlineChangepointDetector(
            hazard(lam),
            online_likelihoods.StudentT(**prior, device="cpu"),
            max_run_length=bound if bounded else None,
            backend=backend,
        )
        for backend in ("torch", "rust")
    )
    for x in data:
        expected, actual = on_torch.update(x), on_rust.update(x)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert (actual - expected).abs().max().item() <= tolerance(name, dtype)
        assert on_rust.map_run_length == on_torch.map_run_length
    assert on_rust.t == on_torch.t == len(data)


@needs_rust
@pytest.mark.math
@pytest.mark.parametrize("bounded", [False, True], ids=["exact", "bounded"])
def test_densities_below_the_float32_range_keep_the_posterior(bounded):
    # Data at 0 and then at 40 under a tight prior. The `f64.` columns are a
    # float64 recursion written in NumPy (libbcpd/tools/make_fixtures.py).
    f = fixture("torch_underflow")
    data, lam, prior, bound = from_fixture("torch_underflow")
    detector = OnlineChangepointDetector(
        hazard(lam),
        online_likelihoods.StudentT(**prior, device="cpu"),
        max_run_length=bound if bounded else None,
        backend="rust",
    )
    prefix = "f64.bounded." if bounded else "f64."
    kept = {int(t) for t in f[f"{prefix}columns"]}
    assert max(kept) > 40, "no column after the jump at index 40"
    for t, x in enumerate(data, start=1):
        posterior = detector.update(x).double().numpy()
        assert posterior.sum() == pytest.approx(1.0, abs=1e-5)
        if t in kept:
            # Measured: 2.9e-5 with the bound, 1.8e-7 without.
            assert np.abs(posterior - f[f"{prefix}col.{t}"]).max() < 5e-4
        assert detector.map_run_length == f[f"{prefix}map_run_lengths"][t]


@needs_rust
@pytest.mark.math
def test_one_outlier_keeps_the_posterior():
    # Only some densities of the outlier are below the float32 range. The
    # reference is written from Adams & MacKay (2007) and Murphy (2007), in
    # float64.
    data = np.random.default_rng(7).normal(size=200)
    data[150] = 25.0
    expected = reference_mv_bocpd(
        data[:, None],
        lam=250,
        dof0=200.0,
        kappa0=1.0,
        mu0=np.zeros(1),
        W0=np.array([[1 / 200]]),
    )
    prior = online_likelihoods.StudentT(100.0, 100.0, 1.0, 0.0, device="cpu")
    R, map_run_lengths = online_changepoint_detection(
        data, hazard(250), prior, backend="rust"
    )
    assert np.abs(R.numpy() - expected).max() < 1e-5
    assert map_run_lengths.tolist() == expected.argmax(axis=0).tolist()


@needs_rust
@pytest.mark.behavior
def test_underflow_gives_one_changepoint_in_the_batch_detector():
    data, lam, prior, _ = from_fixture("torch_underflow")
    R, _ = online_changepoint_detection(
        torch.tensor(data),
        hazard(lam),
        online_likelihoods.StudentT(**prior, device="cpu"),
        backend="rust",
    )
    assert get_map_changepoints(R).tolist() == [40]


# --- models and arguments that the extension does not support ----------------


class CustomPartial(partial):
    """A subclass may compute anything, as a likelihood subclass may."""

    def __call__(self, r):
        return torch.clamp((r + 1) / 100, max=0.5)


class CustomStudentT(online_likelihoods.StudentT):
    """A subclass may compute anything, so it is not a ``StudentT`` here."""


def used_likelihood():
    likelihood = online_likelihoods.StudentT(device="cpu")
    likelihood.update_theta(torch.tensor(0.5))
    return likelihood


UNSUPPORTED = {
    "lambda": (lambda r: constant_hazard(50, r), None, "constant_hazard, lam"),
    "negative-binomial": (
        partial(negative_binomial_hazard, 3, 0.02),
        None,
        "constant_hazard, lam",
    ),
    "partial-subclass": (
        CustomPartial(constant_hazard, 50),
        None,
        "constant_hazard, lam",
    ),
    "subclass": (
        None,
        CustomStudentT,
        "online_likelihoods.StudentT, online_likelihoods.NormalKnownVariance, "
        "online_likelihoods.Poisson, online_likelihoods.MultivariateT, got "
        "tests.test_rust_backend.CustomStudentT",
    ),
    "offline-likelihood": (
        None,
        lambda: offline_likelihoods.StudentT(device="cpu"),
        "online_likelihoods.StudentT",
    ),
    "used-likelihood": (None, used_likelihood, "create a new StudentT"),
}


def batch(hazard_function, likelihood, **kwargs):
    return online_changepoint_detection(
        torch.zeros(5), hazard_function, likelihood, backend="rust", **kwargs
    )


def streaming(hazard_function, likelihood, **kwargs):
    return OnlineChangepointDetector(
        hazard_function, likelihood, backend="rust", **kwargs
    )


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize("case", UNSUPPORTED)
def test_an_unsupported_model_names_what_is_supported(case, run):
    # Needs no extension: the model is checked before the extension loads.
    hazard_function, make_likelihood, message = UNSUPPORTED[case]
    likelihood = (
        make_likelihood()
        if make_likelihood
        else online_likelihoods.StudentT(device="cpu")
    )
    with pytest.raises(ValueError, match=message):
        run(hazard_function or hazard(50), likelihood)


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
def test_an_accelerator_is_rejected(run):
    with pytest.raises(ValueError, match="CPU only"):
        run(hazard(50), online_likelihoods.StudentT(device="cpu"), device="cuda")


@pytest.mark.behavior
def test_an_unknown_backend_is_rejected():
    for bad in ("numpy", "auto", None):
        with pytest.raises(ValueError, match="'torch', 'rust'"):
            online_changepoint_detection(
                torch.zeros(5),
                hazard(50),
                online_likelihoods.StudentT(device="cpu"),
                backend=bad,
            )
        with pytest.raises(ValueError, match="'torch', 'rust'"):
            OnlineChangepointDetector(
                hazard(50), online_likelihoods.StudentT(device="cpu"), backend=bad
            )


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize(
    "hazard_function",
    [
        partial(constant_hazard, 40),
        partial(partial(constant_hazard, device="cpu"), 40),
        partial(constant_hazard, np.float64(40)),
    ],
)
def test_every_spelling_of_the_constant_hazard_is_read(hazard_function):
    R, _ = batch(hazard_function, online_likelihoods.StudentT(device="cpu"))
    assert torch.allclose(R[0, 1:], torch.tensor(1 / 40), rtol=0, atol=1e-7)


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize(
    "hazard_function",
    [
        partial(constant_hazard),
        partial(constant_hazard, lam=40),
        partial(constant_hazard, 40, lam=50),
        partial(constant_hazard, r=5),
        partial(constant_hazard, 40, torch.zeros(1)),
        partial(constant_hazard, "40"),
    ],
    ids=str,
)
def test_a_partial_that_torch_cannot_call_raises_what_torch_raises(
    hazard_function, run
):
    with pytest.raises(Exception) as on_torch:  # noqa: B017, PT011
        online_changepoint_detection(
            torch.zeros(5), hazard_function, online_likelihoods.StudentT(device="cpu")
        )
    with pytest.raises(on_torch.type):
        run(hazard_function, online_likelihoods.StudentT(device="cpu"))


# --- the extension is optional -----------------------------------------------


@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize(
    "likelihood",
    [
        online_likelihoods.StudentT,
        online_likelihoods.NormalKnownVariance,
        online_likelihoods.Poisson,
    ],
)
def test_a_missing_extension_says_how_to_build_it(run, likelihood, monkeypatch):
    monkeypatch.setattr(_rust_backend, "_native", None)
    with pytest.raises(ImportError, match=r"pip install -e \."):
        run(hazard(50), likelihood(device="cpu"))
    # The default backend does not need it.
    online_changepoint_detection(
        torch.zeros(5),
        hazard(50),
        online_likelihoods.StudentT(device="cpu"),
        device="cpu",
    )


@pytest.mark.behavior
def test_the_package_imports_without_the_extension():
    # A checkout that was never built. None makes the import system raise
    # ModuleNotFoundError for this name.
    script = """
import sys
sys.modules["bayesian_changepoint_detection._native"] = None
import torch
import bayesian_changepoint_detection as bcpd
from functools import partial

def run(**backend):
    return bcpd.online_changepoint_detection(
        torch.zeros(5),
        partial(bcpd.constant_hazard, 50),
        bcpd.StudentT(device="cpu"),
        device="cpu",
        **backend,
    )

run()
try:
    run(backend="rust")
except ImportError as error:
    sys.exit("pip install -e ." not in str(error))
sys.exit(1)
"""
    assert subprocess.run([sys.executable, "-c", script]).returncode == 0


# --- errors ------------------------------------------------------------------


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize(
    "data",
    [
        torch.zeros(0),
        torch.tensor(1.0),
        torch.zeros(10, 2),
        torch.zeros(10, 0),
        torch.zeros(10, 1, 1),
        torch.zeros(10).to(torch.complex64),
        torch.tensor([0.0, float("nan")]),
        [0.0, float("inf")],
        ["a", "b"],
        [[1.0], [1.0, 2.0]],
        None,
    ],
    ids=str,
)
def test_a_bad_series_raises_what_torch_raises(data):
    with pytest.raises(Exception) as on_torch:  # noqa: B017, PT011
        online_changepoint_detection(
            data, hazard(50), online_likelihoods.StudentT(device="cpu")
        )
    with pytest.raises(on_torch.type):
        online_changepoint_detection(
            data, hazard(50), online_likelihoods.StudentT(device="cpu"), backend="rust"
        )


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize(
    "x",
    [
        float("nan"),
        np.float64("inf"),
        torch.zeros(2),
        torch.zeros(0),
        torch.tensor(1j),
        "a",
        None,
    ],
    ids=str,
)
def test_a_bad_observation_raises_what_torch_raises(x):
    on_torch, on_rust = (
        OnlineChangepointDetector(
            hazard(50), online_likelihoods.StudentT(device="cpu"), backend=backend
        )
        for backend in ("torch", "rust")
    )
    with pytest.raises(Exception) as expected:  # noqa: B017, PT011
        on_torch.update(x)
    with pytest.raises(expected.type):
        on_rust.update(x)
    assert on_rust.t == on_torch.t == 0


@pytest.mark.behavior
@pytest.mark.parametrize("lam", [0.5, 0.0, -3.0, float("nan")])
def test_a_hazard_that_is_no_probability_is_rejected(lam, backend):
    with pytest.raises(ValueError, match="lam must be at least 1"):
        detector = OnlineChangepointDetector(
            hazard(lam), online_likelihoods.StudentT(device="cpu"), backend=backend
        )
        detector.update(0.1)


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("run", [batch, streaming])
@pytest.mark.parametrize(
    "prior",
    [{"alpha": 0.0}, {"beta": -1.0}, {"kappa": float("nan")}, {"mu": float("inf")}],
    ids=str,
)
def test_a_prior_that_is_no_distribution_is_rejected(prior, run):
    (name,) = prior
    with pytest.raises(ValueError, match=f"prior parameter {name}"):
        run(hazard(50), online_likelihoods.StudentT(**prior, device="cpu"))


@needs_rust
@pytest.mark.behavior
def test_an_overflow_keeps_the_observations_before_it():
    # The squared residual of 1e30 is above the float32 range.
    detector = streaming(hazard(50), online_likelihoods.StudentT(device="cpu"))
    detector.update_many([0.1, 0.2])
    before = detector.run_length_posterior
    with pytest.raises(ValueError, match="after observation 2"):
        detector.update(1e30)
    assert detector.t == 2
    assert torch.equal(detector.run_length_posterior, before)
    with pytest.raises(ValueError, match="after observation 3"):
        detector.update_many([0.3, 1e30, 0.4])
    assert detector.t == 3
    detector.update(0.4)
    assert detector.t == 4


@needs_rust
@pytest.mark.behavior
def test_a_run_length_that_outgrows_the_bound_raises():
    # With hazard 0 the run length only grows, and the bound drops it.
    never = partial(constant_hazard, float("inf"), device="cpu")
    detector = streaming(
        never, online_likelihoods.StudentT(device="cpu"), max_run_length=3
    )
    detector.update_many([0.1, 0.2, 0.3])
    assert detector.map_run_length == 3
    with pytest.raises(ValueError, match="after observation 3"):
        detector.update(0.4)
    assert detector.t == 3


# --- what the caller's objects look like afterwards --------------------------


@needs_rust
@pytest.mark.behavior
def test_the_likelihood_and_the_data_are_only_read():
    data = torch.tensor(make_data(200)[0])
    before = data.clone()
    likelihood = online_likelihoods.StudentT(0.1, 0.01, 1.0, 0.0, device="cpu")
    R, _ = online_changepoint_detection(data, hazard(50), likelihood, backend="rust")
    again, _ = online_changepoint_detection(
        data, hazard(50), likelihood, backend="rust"
    )
    assert torch.equal(R, again)
    assert torch.equal(data, before)
    # It still holds the prior, so another algorithm can take it.
    _, starts = viterbi_changepoints(data, hazard(50), likelihood, device="cpu")
    fresh = online_likelihoods.StudentT(0.1, 0.01, 1.0, 0.0, device="cpu")
    _, expected = viterbi_changepoints(data, hazard(50), fresh, device="cpu")
    assert starts.tolist() == expected.tolist()


@needs_rust
@pytest.mark.behavior
def test_a_returned_posterior_is_a_copy():
    detector = streaming(hazard(50), online_likelihoods.StudentT(device="cpu"))
    first = detector.update(0.1)
    kept = first.clone()
    first.zero_()
    detector.run_length_posterior.zero_()
    assert torch.equal(detector.run_length_posterior, kept)


@needs_rust
@pytest.mark.behavior
def test_memory_layouts_and_shapes_give_the_same_result():
    series = torch.tensor(make_data(60)[0])
    expected, _ = online_changepoint_detection(
        series, hazard(50), online_likelihoods.StudentT(device="cpu"), backend="rust"
    )
    interleaved = torch.stack([series, -series], dim=1)
    for data in (
        series[:, None],
        interleaved[:, 0],
        series.clone().requires_grad_(),
        series.numpy(),
        series.tolist(),
    ):
        R, _ = online_changepoint_detection(
            data, hazard(50), online_likelihoods.StudentT(device="cpu"), backend="rust"
        )
        assert torch.equal(R, expected)
        assert not R.requires_grad


@needs_rust
@pytest.mark.behavior
def test_the_extension_rejects_a_matrix_it_would_transpose():
    native = _rust_backend._load_extension()
    out = np.zeros((4, 4), dtype=np.float32, order="F")
    with pytest.raises(ValueError, match="C-contiguous"):
        native.online_changepoint_detection(
            np.zeros((3, 1)), out, 50, ("student_t", 0.1, 0.1, 1, 0)
        )


@needs_rust
@pytest.mark.behavior
def test_a_bound_beyond_any_stream_is_no_bound():
    data = make_data(100)[0]
    exact = streaming(hazard(50), online_likelihoods.StudentT(device="cpu"))
    exact.update_many(data)
    for bound in (2**40, 10**30):  # more entries than memory, more than 64 bits
        detector = streaming(
            hazard(50), online_likelihoods.StudentT(device="cpu"), max_run_length=bound
        )
        detector.update_many(data)
        assert detector.max_run_length == bound
        assert torch.equal(detector.run_length_posterior, exact.run_length_posterior)


# --- the native loop and the interpreter -------------------------------------


@needs_rust
@pytest.mark.behavior
def test_other_threads_run_during_a_native_call():
    data = torch.tensor(make_data(4000)[0])
    detector = streaming(hazard(50), online_likelihoods.StudentT(device="cpu"))
    worker = threading.Thread(target=detector.update_many, args=(data,))
    ticks = 0
    worker.start()
    while worker.is_alive():
        time.sleep(0.001)
        ticks += 1
    assert detector.t == len(data)
    # The call takes about 0.3 s. With the GIL held there would be no tick
    # until its end.
    assert ticks > 10


@needs_rust
@pytest.mark.behavior
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs POSIX timers")
def test_a_signal_interrupts_a_native_call():
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    detector = streaming(
        hazard(50), online_likelihoods.StudentT(device="cpu"), max_run_length=1000
    )
    data = torch.zeros(1_000_000, dtype=torch.float64)  # half a minute or more
    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.05)
    try:
        with pytest.raises(KeyboardInterrupt):
            detector.update_many(data)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert 0 < detector.t < len(data)
    detector.update(0.0)  # still usable
