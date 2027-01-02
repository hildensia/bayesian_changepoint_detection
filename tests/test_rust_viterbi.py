"""
``viterbi_changepoints`` with ``backend="rust"``, and what both backends
share.

The ``math`` tests compare the path with two references that share no code
with the package. The first enumerates every segmentation of a short series
and scores it with the chain rule of scipy predictive densities. The second
is a float64 NumPy recursion on the same densities, for longer series. The
``behavior`` tests compare the two backends call by call, pin how each
breaks a tie and where float32 scores make Torch differ, and pin the errors.
"""

import itertools
import signal
from functools import partial

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    _rust_backend,
    constant_hazard,
    negative_binomial_hazard,
    offline_likelihoods,
    online_likelihoods,
    viterbi_changepoints,
)
from bayesian_changepoint_detection.torch import _rust_adapter
from benchmarks.workloads import make_counts, make_data
from tests._backends import needs_rust
from tests.test_online_large_offsets import three_segments
from tests.test_online_underflow import (
    MultivariateTReference,
    NormalKnownVarianceReference,
    PoissonReference,
    StudentTReference,
)

CPU = {"device": "cpu"}

# The log probability of the path, relative to the value. The scores of the
# extension are float64. Measured against the enumeration: 6.4e-16. Measured
# against the NumPy recursion: 7.1e-15.
SCORE_TOLERANCE = 1e-11


def short_levels():
    rng = np.random.default_rng(31)
    parts = [
        rng.normal(level, 0.5, size) for level, size in ((0.3, 4), (5, 3), (-2, 3))
    ]
    return np.concatenate(parts)


def short_counts():
    rng = np.random.default_rng(32)
    parts = [rng.poisson(rate, size) for rate, size in ((2, 4), (40, 3), (9, 3))]
    return np.concatenate(parts).astype(float)


def short_vectors():
    rng = np.random.default_rng(33)
    return np.concatenate([rng.normal(0.3, 0.5, (4, 2)), rng.normal(5.0, 0.5, (4, 2))])


# name -> (likelihood, the same model on scipy densities, a series for the
# enumeration, a longer series)
MODELS = {
    "student-t": (
        lambda: online_likelihoods.StudentT(1.5, 0.7, 2.5, -0.4, **CPU),
        lambda: StudentTReference(1.5, 0.7, 2.5, -0.4),
        short_levels,
        lambda: make_data(300, segment_length=75)[0],
    ),
    "normal-known-variance": (
        lambda: online_likelihoods.NormalKnownVariance(0.7, -0.4, 2.5, **CPU),
        lambda: NormalKnownVarianceReference(0.7, -0.4, 2.5),
        short_levels,
        lambda: make_data(300, segment_length=75)[0],
    ),
    "poisson": (
        lambda: online_likelihoods.Poisson(1.5, 0.4, **CPU),
        lambda: PoissonReference(1.5, 0.4),
        short_counts,
        lambda: make_counts(300, segment_length=75)[0],
    ),
    "multivariate-t": (
        lambda: online_likelihoods.MultivariateT(dims=2, **CPU),
        lambda: MultivariateTReference(2, 3),
        short_vectors,
        lambda: make_data(120, dims=2, segment_length=40)[0],
    ),
}

# name -> (hazard function, the same hazard in float64 NumPy). Every value
# is a power of two, so the float32 that the hazard function returns is the
# float64 of the reference.
HAZARDS = {
    "constant": (partial(constant_hazard, 4, **CPU), lambda r: np.full(len(r), 0.25)),
    "varying": (
        lambda r: 2.0 ** -(1 + r.clamp(max=5)),
        lambda r: 2.0 ** -(1.0 + np.minimum(r, 5)),
    ),
    # Above 1/2: the path ends with a changepoint after the last observation.
    "frequent": (
        partial(constant_hazard, 1.6, **CPU),
        lambda r: np.full(len(r), 0.625),
    ),
}


def run(data, hazard_function, likelihood, backend="rust"):
    return viterbi_changepoints(
        torch.as_tensor(data), hazard_function, likelihood, backend=backend, **CPU
    )


def log_probability(data, hazard_function, likelihood):
    """The log probability of the path, which the extension returns and the
    package does not."""
    data = torch.as_tensor(data)
    model = _rust_adapter.parse_model(hazard_function, likelihood, torch.device("cpu"))
    rows = _rust_adapter._rows(data, model.dims)
    hazard = _rust_adapter._series_hazard(model, len(rows))
    return _rust_backend._load_extension().viterbi_changepoints(
        rows, hazard, model.likelihood
    )[1]


# --- references ---------------------------------------------------------------


def segment_log_marginals(data, make_model):
    """``P[s][e]``: the log marginal likelihood of ``data[s:e]``, as the sum
    of the log predictive density of each of its observations given the ones
    before it in the segment."""
    n = len(data)
    # Row n is the empty segment after a changepoint at the end.
    P = [[0.0] * (n + 1) for _ in range(n + 1)]
    for s in range(n):
        model = make_model()
        for e in range(s, n):
            # The last entry is the run that holds every observation so far.
            P[s][e + 1] = P[s][e] + float(model.log_predictive(data[e])[-1])
            model.update(data[e])
    return P


def enumerate_paths(data, make_model, hazard):
    """The most probable sequence of run lengths, its log probability, and
    the gap to the second one, over every choice of end or no end after each
    observation, the last one included. Exponential in ``len(data)``."""
    n = len(data)
    P = segment_log_marginals(data, make_model)
    H = hazard(np.arange(n))
    scored = []
    for ends in itertools.product([False, True], repeat=n):
        log_p, start, run_lengths = 0.0, 0, [0]
        for i, end in enumerate(ends):
            h = H[i - start]
            log_p += np.log(h) if end else np.log1p(-h)
            if end:
                log_p += P[start][i + 1]
                start = i + 1
            run_lengths.append(i + 1 - start)
        scored.append((log_p + P[start][n], run_lengths))
    scored.sort(key=lambda entry: entry[0], reverse=True)
    (best, run_lengths), (second, _) = scored[:2]
    return run_lengths, best, best - second


def reference_viterbi(data, model, hazard, relative_densities=False):
    """Adams & MacKay (2007), algorithm 1, with a maximum in place of the
    sum over run lengths, in float64 NumPy on logarithms.

    Returns the run lengths of the best path and its log probability. With
    ``relative_densities`` the largest log density of each observation is
    subtracted from all of them. Every path holds one density per
    observation, so the path is the same, and the returned value is no
    longer its log probability.
    """
    scores, origins = np.zeros(1), []
    with np.errstate(divide="ignore"):
        for x in data:
            H = hazard(np.arange(len(scores)))
            densities = model.log_predictive(x)
            if relative_densities:
                densities = densities - densities.max()
            joint = scores + densities
            ended = joint + np.log(H)
            origins.append(int(np.argmax(ended)))
            scores = np.concatenate([[ended.max()], joint + np.log1p(-H)])
            model.update(x)
    path = [int(np.argmax(scores))]
    for origin in reversed(origins):
        path.append(origin if path[-1] == 0 else path[-1] - 1)
    return path[::-1], float(scores.max())


# --- against independent mathematics -----------------------------------------


@pytest.mark.math
@pytest.mark.parametrize("hazard", HAZARDS)
@pytest.mark.parametrize("model", MODELS)
def test_the_path_is_the_best_of_all_segmentations(model, hazard, backend):
    likelihood, reference_model, series, _ = MODELS[model]
    hazard_function, reference_hazard = HAZARDS[hazard]
    data = series()
    expected, best, gap = enumerate_paths(data, reference_model, reference_hazard)
    # Wide enough for the float32 scores of Torch, which are off by about
    # 1e-5 here. Measured: at least 0.007.
    assert gap > 1e-3

    path, changepoints = run(data, hazard_function, likelihood(), backend)

    assert path.tolist() == expected
    assert changepoints.tolist() == [t for t in range(1, len(path)) if expected[t] == 0]
    if backend == "rust":
        score = log_probability(data, hazard_function, likelihood())
        assert abs(score - best) <= SCORE_TOLERANCE * abs(best)


@needs_rust
@pytest.mark.math
@pytest.mark.parametrize("hazard", HAZARDS)
@pytest.mark.parametrize("model", MODELS)
def test_the_scores_agree_with_a_float64_recursion(model, hazard):
    likelihood, reference_model, _, series = MODELS[model]
    hazard_function, reference_hazard = HAZARDS[hazard]
    data = series()
    expected, best = reference_viterbi(data, reference_model(), reference_hazard)

    path, _ = run(data, hazard_function, likelihood())

    assert path.tolist() == expected
    score = log_probability(data, hazard_function, likelihood())
    assert abs(score - best) <= SCORE_TOLERANCE * abs(best)


def far_series():
    """Three segments near ``1e10`` for a prior mean of 0. The posterior
    mean of a run reaches the data slowly, so the best log density of each
    of the first observations is between ``-1e19`` and ``-1e15``."""
    return three_segments(1e10, length=70, seed=3)


def far_likelihood():
    return online_likelihoods.NormalKnownVariance(1.0, 0.0, 4.0, **CPU)


FAR_LAM = 50


@needs_rust
@pytest.mark.math
def test_data_far_from_the_prior_mean_keep_the_hazard():
    data = far_series()
    expected, _ = reference_viterbi(
        data,
        NormalKnownVarianceReference(1.0, 0.0, 4.0),
        lambda r: np.full(len(r), 1 / FAR_LAM),
        relative_densities=True,
    )
    path, changepoints = run(data, partial(constant_hazard, FAR_LAM), far_likelihood())
    assert path.tolist() == expected
    # A new segment would start from the prior mean again, so there is none.
    assert changepoints.numel() == 0


# --- the two backends ---------------------------------------------------------


def logistic(r):
    """A hazard that rises from 0.0001 to 0.05 around run length 60."""
    return 0.05 / (1 + torch.exp(-(r - 60) / 10))


BENCHMARK_HAZARDS = {
    "constant": partial(constant_hazard, 250, **CPU),
    "negative-binomial": partial(negative_binomial_hazard, 3, 0.02, **CPU),
    "logistic": logistic,
}

# name -> (likelihood, series)
BENCHMARK_MODELS = {
    "student-t": (
        lambda: online_likelihoods.StudentT(0.1, 0.1, 1.0, 0.0, **CPU),
        lambda: make_data(1000)[0],
    ),
    "normal-known-variance": (
        lambda: online_likelihoods.NormalKnownVariance(**CPU),
        lambda: make_data(1000)[0],
    ),
    "poisson": (
        lambda: online_likelihoods.Poisson(**CPU),
        lambda: make_counts(1000)[0],
    ),
    "multivariate-t": (
        lambda: online_likelihoods.MultivariateT(dims=3, **CPU),
        lambda: make_data(400, dims=3)[0],
    ),
}


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("hazard", BENCHMARK_HAZARDS)
@pytest.mark.parametrize("model", BENCHMARK_MODELS)
def test_rust_agrees_with_torch(model, hazard):
    likelihood, series = BENCHMARK_MODELS[model]
    data = series()
    expected_path, expected_changepoints = run(
        data, BENCHMARK_HAZARDS[hazard], likelihood(), "torch"
    )

    path, changepoints = run(data, BENCHMARK_HAZARDS[hazard], likelihood())

    assert torch.equal(path, expected_path)
    assert torch.equal(changepoints, expected_changepoints)
    assert (path.dtype, changepoints.dtype) == (torch.long, torch.long)
    assert changepoints.numel() >= 3


class Flat:
    """A model under which every observation has density 1 at every run
    length. Only Torch takes it."""

    device = torch.device("cpu")

    def __init__(self):
        self.t = 0

    def pdf(self, x):
        self.t += 1
        return torch.zeros(self.t)

    def update_theta(self, x, t=None):
        pass


@pytest.mark.behavior
def test_equal_paths_go_to_a_changepoint_after_every_observation():
    # With H = 1/2 every path has the same probability under `Flat`, so
    # every maximum is a tie between all the run lengths, and `torch.argmax`
    # returns the first one. The crate has the same test with the same
    # model (`libbcpd/core/tests/parity/viterbi.rs`).
    path, changepoints = run(
        torch.zeros(6), partial(constant_hazard, 2), Flat(), "torch"
    )
    assert path.tolist() == [0] * 7
    assert changepoints.tolist() == [1, 2, 3, 4, 5, 6]


@pytest.mark.behavior
def test_a_hazard_of_one_half_ends_the_path_with_a_changepoint(backend):
    # The end of a run and its growth then have the same probability, so the
    # last maximum is a tie, which the smallest run length wins.
    data = make_data(12)[0]
    likelihood = online_likelihoods.StudentT(0.1, 0.1, 1.0, 0.0, **CPU)
    path, changepoints = run(data, partial(constant_hazard, 2), likelihood, backend)
    assert path[-1] == 0
    # The series has no observation 12.
    assert changepoints[-1] == len(data)


@pytest.mark.behavior
@pytest.mark.parametrize("lam", [1.0, float("inf")])
def test_the_extreme_hazards_give_the_degenerate_paths(lam, backend):
    data = make_data(12)[0]
    likelihood = online_likelihoods.StudentT(0.1, 0.1, 1.0, 0.0, **CPU)
    path, changepoints = run(data, partial(constant_hazard, lam), likelihood, backend)
    if lam == 1.0:
        assert path.tolist() == [0] * 13
        assert changepoints.tolist() == list(range(1, 13))
    else:
        assert path.tolist() == list(range(13))
        assert changepoints.numel() == 0


@needs_rust
@pytest.mark.behavior
def test_float32_scores_lose_the_hazard_in_torch():
    # The scores of Torch are float32 sums of every log density, near -1e19
    # here, where two neighboring float32 values are 1e12 apart. The
    # logarithm of the hazard is lost, the growth of a run ties with its
    # end, and Torch ends the path with a changepoint. The extension
    # subtracts the largest log density of each observation first.
    data = far_series()
    hazard_function = partial(constant_hazard, FAR_LAM)
    _, torch_changepoints = run(data, hazard_function, far_likelihood(), "torch")
    _, rust_changepoints = run(data, hazard_function, far_likelihood())
    assert torch_changepoints.tolist() == [len(data)]
    assert rust_changepoints.tolist() == []


@needs_rust
@pytest.mark.behavior
def test_a_density_beyond_float32_is_kept_in_float64():
    # The squared distance of 1e25 to the mean overflows float32, so in
    # Torch every density of that observation is -inf and so is every later
    # score: it returns a changepoint at every index from there on, and no
    # error. The statistics of the extension are float64.
    data = np.array([0.0, 1.0, 1e25, 0.5, 0.2])
    hazard_function = partial(constant_hazard, 50)
    student_t = partial(online_likelihoods.StudentT, 0.1, 0.1, 1.0, 0.0, **CPU)
    _, torch_changepoints = run(data, hazard_function, student_t(), "torch")
    _, rust_changepoints = run(data, hazard_function, student_t())
    assert torch_changepoints.tolist() == [2, 3, 4, 5]
    assert rust_changepoints.tolist() == [2, 3]


# --- the contract of the Rust backend -----------------------------------------


@needs_rust
@pytest.mark.behavior
def test_the_likelihood_and_the_data_are_only_read():
    data = torch.tensor(make_data(200)[0])
    before = data.clone()
    likelihood = online_likelihoods.StudentT(0.1, 0.01, 1.0, 0.0, **CPU)
    hazard_function = partial(constant_hazard, 50)
    path, _ = run(data, hazard_function, likelihood)
    again, _ = run(data, hazard_function, likelihood)
    assert torch.equal(path, again)
    assert torch.equal(data, before)
    assert likelihood.t == 0


@needs_rust
@pytest.mark.behavior
def test_memory_layouts_and_shapes_give_the_same_result():
    values = make_data(300)[0]
    hazard_function = partial(constant_hazard, 50)
    student_t = partial(online_likelihoods.StudentT, **CPU)
    expected, _ = run(values, hazard_function, student_t())
    assert expected.shape == (301,)
    strided = torch.tensor(np.repeat(values, 2))[::2]
    for data in (torch.tensor(values).reshape(-1, 1), strided):
        path, _ = run(data, hazard_function, student_t())
        assert torch.equal(path, expected)
    # float32 data are widened, as Torch reads them.
    narrow = torch.tensor(values, dtype=torch.float32)
    path, _ = run(narrow, hazard_function, student_t())
    assert torch.equal(path, run(narrow.double(), hazard_function, student_t())[0])


class Counted:
    """A hazard function that records the run lengths of each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, r):
        self.calls.append(len(r))
        return torch.full_like(r, 0.02)


@needs_rust
@pytest.mark.behavior
def test_the_hazard_function_is_called_once():
    hazard_function = Counted()
    run(make_data(50)[0], hazard_function, online_likelihoods.StudentT(**CPU))
    # Observation t starts from the run lengths 0 .. t.
    assert hazard_function.calls == [50]


class CustomStudentT(online_likelihoods.StudentT):
    """A subclass may compute anything, so it is not a ``StudentT`` here."""


def used_likelihood():
    likelihood = online_likelihoods.StudentT(**CPU)
    likelihood.update_theta(torch.tensor(0.5))
    return likelihood


@pytest.mark.behavior
@pytest.mark.parametrize(
    ("make_likelihood", "message"),
    [
        (CustomStudentT, "online_likelihoods.MultivariateT, got tests"),
        (lambda: offline_likelihoods.StudentT(**CPU), "online_likelihoods.StudentT"),
        (used_likelihood, "create a new StudentT"),
    ],
    ids=["subclass", "offline-likelihood", "used-likelihood"],
)
def test_an_unsupported_model_names_what_is_supported(make_likelihood, message):
    # Needs no extension: the model is checked before the extension loads.
    with pytest.raises(ValueError, match=message):
        run(torch.zeros(5), partial(constant_hazard, 50), make_likelihood())


@pytest.mark.behavior
def test_an_accelerator_and_an_unknown_backend_are_rejected():
    hazard_function = partial(constant_hazard, 50)
    with pytest.raises(ValueError, match="CPU only"):
        viterbi_changepoints(
            torch.zeros(5),
            hazard_function,
            online_likelihoods.StudentT(**CPU),
            device="cuda",
            backend="rust",
        )
    with pytest.raises(ValueError, match="backend must be one of"):
        run(torch.zeros(5), hazard_function, online_likelihoods.StudentT(**CPU), "c")


@pytest.mark.behavior
def test_a_missing_extension_says_how_to_build_it(monkeypatch):
    monkeypatch.setattr(_rust_backend, "_native", None)
    hazard_function = partial(constant_hazard, 50)
    with pytest.raises(ImportError, match=r"pip install -e \."):
        run(torch.zeros(5), hazard_function, online_likelihoods.StudentT(**CPU))
    # The default backend does not need it.
    run(torch.zeros(5), hazard_function, online_likelihoods.StudentT(**CPU), "torch")


@pytest.mark.behavior
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (torch.zeros(0), "at least one observation"),
        (torch.tensor([1.0, float("nan")]), "NaN or Inf"),
        (torch.zeros(4, 2), "expects scalar observations|1-dimensional"),
        (torch.zeros(2, 2, 2), r"shape \[T\] or \[T, D\]"),
    ],
    ids=["empty", "nan", "two-columns", "three-axes"],
)
def test_a_bad_series_is_rejected(data, message):
    with pytest.raises(ValueError, match=message):
        run(data, partial(constant_hazard, 50), online_likelihoods.StudentT(**CPU))


@needs_rust
@pytest.mark.behavior
@pytest.mark.parametrize("value", [1.5, -0.1, float("nan")])
def test_a_hazard_that_is_no_probability_names_its_run_length(value):
    def hazard_function(r):
        return torch.where(r == 3, value, 0.1)

    student_t = partial(online_likelihoods.StudentT, **CPU)
    with pytest.raises(ValueError, match="hazard at run length 3"):
        run(torch.zeros(10), hazard_function, student_t())
    # A series of 3 observations does not read run length 3.
    run(torch.zeros(3), hazard_function, student_t())
    # Torch does not check the hazard, and returns a path.
    run(torch.zeros(10), hazard_function, student_t(), "torch")


@needs_rust
@pytest.mark.behavior
def test_a_value_that_is_no_count_names_its_position():
    data = torch.tensor([3.0, 1.0, 2.5, 4.0])
    with pytest.raises(ValueError, match="observation 2 is not a non-negative integer"):
        run(data, partial(constant_hazard, 50), online_likelihoods.Poisson(**CPU))


@needs_rust
@pytest.mark.behavior
def test_an_observation_that_no_run_length_can_score_raises():
    # The squared distance of 1e200 to the mean overflows float64.
    data = torch.tensor([0.0, 1.0, 1e200, 0.5], dtype=torch.float64)
    normal = partial(online_likelihoods.NormalKnownVariance, **CPU)
    hazard_function = partial(constant_hazard, 50)
    with pytest.raises(ValueError, match="after observation 2"):
        run(data, hazard_function, normal())
    # Torch returns a path, with a changepoint at every index from there on.
    _, changepoints = run(data, hazard_function, normal(), "torch")
    assert changepoints.tolist() == [2, 3, 4]


@needs_rust
@pytest.mark.behavior
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs POSIX timers")
def test_a_signal_interrupts_the_native_call():
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    data = torch.zeros(400_000, dtype=torch.float64)  # minutes
    previous = signal.signal(signal.SIGALRM, interrupt)
    signal.setitimer(signal.ITIMER_REAL, 0.05)
    try:
        with pytest.raises(KeyboardInterrupt):
            run(data, partial(constant_hazard, 50), online_likelihoods.StudentT(**CPU))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
