"""
The online run-length posterior when predictive densities leave float32.

A float32 probability below about ``exp(-103)`` is 0. Up to 1.3.1 the Torch
recursion multiplied such probabilities: a column where every density was
below that range became zeros, and so did every later column, and a column
where only some were kept mass 1 on the wrong run lengths. The ``math`` tests
compare both detectors with a float64 recursion on logarithms, written here in
NumPy from Adams & MacKay (2007), algorithm 1, with scipy predictive
densities. It shares no code with the package. The ``behavior`` tests pin what
happens when no run length has a finite density.
"""

from functools import partial
from typing import Callable, NamedTuple

import numpy as np
import pytest
import torch
from scipy.special import logsumexp
from scipy.stats import multivariate_t, nbinom, norm
from scipy.stats import t as student_t

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    constant_hazard,
    negative_binomial_hazard,
    online_changepoint_detection,
    online_likelihoods,
)

# Smallest float32 above zero is 2 ** -149.
LOG_FLOAT32_TINY = -149 * np.log(2.0)


class ArrayModel:
    """A model whose state is a list of arrays indexed by run length."""

    def prune(self, keep):
        self.state = [values[:keep] for values in self.state]


class StudentTReference(ArrayModel):
    """Normal-Gamma model, Murphy (2007) section 3: Student-t predictive."""

    def __init__(self, alpha, beta, kappa, mu):
        self.prior = [np.array([float(v)]) for v in (alpha, beta, kappa, mu)]
        self.state = list(self.prior)

    def log_predictive(self, x):
        alpha, beta, kappa, mu = self.state
        scale = np.sqrt(beta * (kappa + 1) / (alpha * kappa))
        return student_t.logpdf(x, 2 * alpha, loc=mu, scale=scale)

    def update(self, x):
        alpha, beta, kappa, mu = self.state
        grown = [
            alpha + 0.5,
            beta + kappa * (x - mu) ** 2 / (2 * (kappa + 1)),
            kappa + 1,
            (kappa * mu + x) / (kappa + 1),
        ]
        self.state = [np.concatenate(pair) for pair in zip(self.prior, grown)]


class PoissonReference(ArrayModel):
    """Gamma-Poisson model, Gelman et al. (2013) section 2.6."""

    def __init__(self, alpha, beta):
        self.prior = [np.array([float(v)]) for v in (alpha, beta)]
        self.state = list(self.prior)

    def log_predictive(self, x):
        alpha, beta = self.state
        return nbinom.logpmf(x, alpha, beta / (beta + 1))

    def update(self, x):
        alpha, beta = self.state
        grown = [alpha + x, beta + 1]
        self.state = [np.concatenate(pair) for pair in zip(self.prior, grown)]


class NormalKnownVarianceReference(ArrayModel):
    """Normal-Normal model, Murphy (2007) section 2."""

    def __init__(self, variance, mu, prior_variance):
        self.variance = variance
        self.prior = [np.array([float(v)]) for v in (mu, prior_variance)]
        self.state = list(self.prior)

    def log_predictive(self, x):
        mu, var = self.state
        return norm.logpdf(x, mu, np.sqrt(var + self.variance))

    def update(self, x):
        mu, var = self.state
        var_new = 1 / (1 / var + 1 / self.variance)
        grown = [var_new * (mu / var + x / self.variance), var_new]
        self.state = [np.concatenate(pair) for pair in zip(self.prior, grown)]


class MultivariateTReference:
    """Normal-Wishart model, Murphy (2007) eqs. 251-254, 258, with ``W = I / dof``."""

    def __init__(self, dims, dof):
        self.dims = dims
        self.prior = (np.zeros(dims), 1.0, float(dof), np.eye(dims) * dof)
        self.state = [self.prior]

    def log_predictive(self, x):
        out = []
        for mu, kappa, nu, w_inv in self.state:
            t_dof = nu - self.dims + 1
            shape = w_inv * (kappa + 1) / (kappa * t_dof)
            out.append(multivariate_t.logpdf(x, loc=mu, shape=shape, df=t_dof))
        return np.array(out)

    def update(self, x):
        grown = [
            (
                (kappa * mu + x) / (kappa + 1),
                kappa + 1,
                nu + 1,
                w_inv + kappa / (kappa + 1) * np.outer(x - mu, x - mu),
            )
            for mu, kappa, nu, w_inv in self.state
        ]
        self.state = [self.prior, *grown]

    def prune(self, keep):
        self.state = self.state[:keep]


def reference_log_bocpd(data, model, hazard, max_run_length=None):
    """Columns of the run-length posterior, float64, on logarithms.

    ``hazard(r)`` gives ``H`` for an array of run lengths. With
    ``max_run_length`` K, each column is conditioned on run length <= K and
    the parameters of longer runs are dropped. Returns ``R`` in the layout of
    the library: ``R[r, t]`` after ``t`` observations.
    """
    T = len(data)
    R = np.zeros((T + 1, T + 1))
    R[0, 0] = 1.0
    log_posterior = np.zeros(1)
    with np.errstate(divide="ignore"):
        for t, x in enumerate(data):
            n = len(log_posterior)
            H = hazard(np.arange(n))
            joint = log_posterior + model.log_predictive(x)
            log_posterior = np.concatenate(
                [[logsumexp(joint + np.log(H))], joint + np.log1p(-H)]
            )
            model.update(x)
            if max_run_length is not None:
                log_posterior = log_posterior[: max_run_length + 1]
                model.prune(max_run_length + 1)
            log_posterior = log_posterior - logsumexp(log_posterior)
            R[: len(log_posterior), t + 1] = np.exp(log_posterior)
    return R


def constant(lam):
    return lambda r: np.full(len(r), 1.0 / lam)


def rising(r):
    """A hazard that depends on the run length, on arrays and on tensors."""
    return (r + 1).clip(max=50) / 100


def minimum_length(r):
    """No changepoint before run length 2. A hazard with zeros keeps run
    length 0 alive only through the run lengths where it is positive."""
    return (r >= 2) * 0.1


def negative_binomial_reference(k, p):
    """``P(length = r + 1) / P(length >= r + 1)`` for lengths ``k + NB(k, p)``."""
    return lambda r: nbinom.pmf(r + 1 - k, k, p) / nbinom.sf(r - k, k, p)


def outlier_series():
    # Standard normal data with one point at 25 standard deviations. Its
    # density under the long runs is below the float32 range, and under the
    # short ones it is not.
    x = np.random.default_rng(7).normal(size=300)
    x[150] = 25.0
    return x


def jump_series():
    # A jump of 300 standard deviations of the noise: every density of the
    # first point after it is below the float32 range.
    rng = np.random.default_rng(3)
    return np.concatenate([rng.normal(0.0, 0.1, 40), rng.normal(30.0, 0.1, 40)])


def spike_series():
    # After the level change at index 26 and the spike at index 28, the run
    # lengths below 2 hold nearly all the mass, and the hazard is zero there.
    return np.array([10.0] * 26 + [0.0] * 2 + [-100.0] * 3 + [60.0] * 13)


def count_series():
    rng = np.random.default_rng(0)
    return np.concatenate([rng.poisson(rate, 50) for rate in (150, 400, 150)]).astype(
        float
    )


def level_series():
    # The prior predictive of NormalKnownVariance() is N(0, 2): a level of
    # 100 is below the float32 range from the first observation on.
    rng = np.random.default_rng(1)
    return np.concatenate([rng.normal(100.0, 1.0, 40), rng.normal(130.0, 1.0, 40)])


def vector_series():
    rng = np.random.default_rng(5)
    return np.concatenate(
        [rng.normal(0.0, 1.0, (40, 2)), rng.normal(60.0, 1.0, (40, 2))]
    )


CPU = {"device": "cpu"}


class Case(NamedTuple):
    series: Callable
    likelihood: Callable
    reference_model: Callable
    hazard: Callable
    reference_hazard: Callable
    # Largest difference of a probability from the reference that is
    # accepted, without and with a bound on the run length. Measured: at
    # most 1.0e-5 and 1.1e-5, except for the two wide tolerances. Those come
    # from the float32 log densities of the likelihood, which are sums of
    # terms near 1e5 (Poisson) and 5e3 (NormalKnownVariance). A float64
    # recursion on those float32 densities differs from the reference by as
    # much: 7.8e-4 and 1.3e-4.
    tolerance: float = 5e-5
    bounded_tolerance: float = 5e-5


def student_t_jump(hazard, reference_hazard):
    return Case(
        jump_series,
        lambda: online_likelihoods.StudentT(50.0, 1.0, 1.0, 0.0, **CPU),
        lambda: StudentTReference(50.0, 1.0, 1.0, 0.0),
        hazard,
        reference_hazard,
    )


CASES = {
    "student-t-outlier": Case(
        outlier_series,
        lambda: online_likelihoods.StudentT(100.0, 100.0, 1.0, 0.0, **CPU),
        lambda: StudentTReference(100.0, 100.0, 1.0, 0.0),
        partial(constant_hazard, 250, **CPU),
        constant(250),
    ),
    "student-t-jump": student_t_jump(
        partial(constant_hazard, 100, **CPU), constant(100)
    ),
    "student-t-jump-rising-hazard": student_t_jump(rising, rising),
    "student-t-jump-negative-binomial-hazard": student_t_jump(
        partial(negative_binomial_hazard, 3, 0.05, **CPU),
        negative_binomial_reference(3, 0.05),
    ),
    "student-t-spikes-minimum-length-hazard": Case(
        spike_series,
        lambda: online_likelihoods.StudentT(1000.0, 10.0, 0.01, 0.0, **CPU),
        lambda: StudentTReference(1000.0, 10.0, 0.01, 0.0),
        minimum_length,
        minimum_length,
    ),
    "poisson-rates": Case(
        count_series,
        lambda: online_likelihoods.Poisson(**CPU),
        lambda: PoissonReference(1.0, 1.0),
        partial(constant_hazard, 100, **CPU),
        constant(100),
        bounded_tolerance=4e-3,
    ),
    "normal-known-variance-level": Case(
        level_series,
        lambda: online_likelihoods.NormalKnownVariance(**CPU),
        lambda: NormalKnownVarianceReference(1.0, 0.0, 1.0),
        partial(constant_hazard, 100, **CPU),
        constant(100),
        bounded_tolerance=6e-4,
    ),
    "multivariate-t-jump": Case(
        vector_series,
        lambda: online_likelihoods.MultivariateT(dims=2, dof=50, **CPU),
        lambda: MultivariateTReference(2, 50),
        partial(constant_hazard, 100, **CPU),
        constant(100),
    ),
}


def densities_below_float32(case):
    """Per observation: (some, all) densities are below the float32 range."""
    model = case.reference_model()
    some, every = [], []
    for x in case.series():
        below = model.log_predictive(x) < LOG_FLOAT32_TINY
        some.append(below.any())
        every.append(below.all())
        model.update(x)
    return np.array(some), np.array(every)


@pytest.mark.math
def test_the_series_have_densities_below_the_float32_range():
    some, every = densities_below_float32(CASES["student-t-outlier"])
    assert some[150] and not every.any()
    for name, case in CASES.items():
        if name != "student-t-outlier":
            assert densities_below_float32(case)[1].any(), name


@pytest.mark.math
@pytest.mark.parametrize("name", CASES)
def test_batch_posterior_matches_float64_log_recursion(name):
    case = CASES[name]
    data = case.series()
    expected = reference_log_bocpd(data, case.reference_model(), case.reference_hazard)

    R, map_run_lengths = online_changepoint_detection(
        torch.tensor(data), case.hazard, case.likelihood(), device="cpu"
    )

    assert R.dtype == torch.float32
    assert R.shape == expected.shape
    assert np.abs(R.numpy() - expected).max() < case.tolerance
    assert np.abs(R.sum(0).numpy() - 1.0).max() < 5e-5
    assert map_run_lengths.tolist() == expected.argmax(axis=0).tolist()


@pytest.mark.math
@pytest.mark.parametrize("max_run_length", [None, 30], ids=["exact", "bounded"])
@pytest.mark.parametrize("name", CASES)
def test_streaming_posterior_matches_float64_log_recursion(name, max_run_length):
    case = CASES[name]
    tolerance = case.tolerance if max_run_length is None else case.bounded_tolerance
    data = case.series()
    expected = reference_log_bocpd(
        data, case.reference_model(), case.reference_hazard, max_run_length
    )

    detector = OnlineChangepointDetector(
        case.hazard, case.likelihood(), max_run_length=max_run_length
    )
    for t, x in enumerate(torch.tensor(data), start=1):
        posterior = detector.update(x)
        column = expected[: len(posterior), t]
        assert posterior.dtype == torch.float32
        assert np.abs(posterior.numpy() - column).max() < tolerance, t
        assert detector.map_run_length == column.argmax(), t


class Float64Likelihood(online_likelihoods.BaseLikelihood):
    """A user likelihood whose log densities are float64."""

    def __init__(self):
        super().__init__(device="cpu")
        self.n = 1

    def pdf(self, data):
        return -0.5 * float(data) ** 2 * torch.ones(self.n, dtype=torch.float64)

    def update_theta(self, data, **kwargs):
        self.n += 1


@pytest.mark.behavior
def test_the_posterior_is_float32_whatever_the_likelihood_returns():
    hazard = partial(constant_hazard, 100, **CPU)
    detector = OnlineChangepointDetector(hazard, Float64Likelihood(), device="cpu")
    for x in [0.1, -0.3]:
        assert detector.update(x).dtype == torch.float32
    assert detector.run_length_posterior.dtype == torch.float32
    R, _ = online_changepoint_detection(
        torch.tensor([0.1, -0.3]), hazard, Float64Likelihood(), device="cpu"
    )
    assert R.dtype == torch.float32


def no_finite_density():
    """Three ordinary observations, then one whose squared distance to the
    mean overflows float32 under every run length."""
    return [0.1, -0.3, 0.2], 1e30


@pytest.mark.behavior
def test_batch_raises_when_no_run_length_has_a_finite_density():
    start, far = no_finite_density()
    with pytest.raises(ValueError, match="no run length .* observation 3"):
        online_changepoint_detection(
            torch.tensor([*start, far]),
            partial(constant_hazard, 100, **CPU),
            online_likelihoods.StudentT(**CPU),
            device="cpu",
        )


@pytest.mark.behavior
@pytest.mark.parametrize("max_run_length", [None, 2], ids=["exact", "bounded"])
def test_streaming_raises_and_keeps_its_state(max_run_length):
    start, far = no_finite_density()

    def make():
        detector = OnlineChangepointDetector(
            partial(constant_hazard, 100, **CPU),
            online_likelihoods.StudentT(**CPU),
            max_run_length=max_run_length,
        )
        detector.update_many(start)
        return detector

    detector, untouched = make(), make()
    before = detector.run_length_posterior
    with pytest.raises(ValueError, match="no run length .* observation 3"):
        detector.update(far)
    assert detector.t == 3
    assert torch.equal(detector.run_length_posterior, before)
    # The likelihood's parameters are those of three observations as well.
    assert torch.equal(detector.update(0.4), untouched.update(0.4))


@pytest.mark.behavior
def test_a_rejected_first_observation_does_not_become_the_origin():
    # StudentT keeps its means relative to the first observation it sees.
    def make():
        return OnlineChangepointDetector(
            partial(constant_hazard, 100, **CPU), online_likelihoods.StudentT(**CPU)
        )

    detector, untouched = make(), make()
    with pytest.raises(ValueError, match="no run length .* observation 0"):
        detector.update(1e30)
    assert detector.t == 0
    for x in [0.1, -0.3, 0.2]:
        assert torch.equal(detector.update(x), untouched.update(x))


@pytest.mark.behavior
def test_streaming_raises_when_the_bound_drops_all_the_mass():
    # A hazard of zero keeps all the mass on the longest run, which the bound
    # drops once the stream is longer than it.
    detector = OnlineChangepointDetector(
        partial(constant_hazard, float("inf"), **CPU),
        online_likelihoods.StudentT(**CPU),
        max_run_length=2,
    )
    detector.update_many([0.1, -0.3])
    before = detector.run_length_posterior
    with pytest.raises(ValueError, match="no run length"):
        detector.update(0.2)
    assert detector.t == 2
    assert torch.equal(detector.run_length_posterior, before)
    assert detector.likelihood_model.alpha.shape[0] == 3
