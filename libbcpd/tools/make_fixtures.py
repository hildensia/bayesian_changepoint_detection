"""
Write the reference results that the tests of the `bcpd` crate read.

Rust cannot call Python from `cargo test`, so this script runs the Python
references once and stores their results as text in
`libbcpd/core/tests/fixtures/`. The fixtures are committed. Run the script
again after a change to a reference, from the repository root:

    PYTHONPATH=. python libbcpd/tools/make_fixtures.py

It needs the development install (`pip install -e ".[dev]"`): torch, NumPy
and scipy. The same versions give the same files; a different torch build
can move the float32 results in their last digits.

Three kinds of reference, by file name:

- `math_*`: independent mathematics. `scipy` densities on posteriors
  computed in closed form from each segment, exact rational arithmetic, and
  an enumeration of every segmentation with closed-form marginal
  likelihoods. They share no code and no recursion with either
  implementation.
- `numpy_*`: `tests/_reference_bocpd.py`, the float64 NumPy recursion the
  Python suite uses, with and without a bound on the run length.
- `torch_*`: the Torch detectors of this package. They pin the behavior of
  the Python backend. Each also carries a reference that tells which side an
  observed difference comes from: a float64 NumPy recursion on the same
  series (`f64.*` keys) for the online detectors, whose state is float32,
  and segment log likelihoods from exact sums (`exact.*` keys) for
  `torch_offline_jumps`, which is float64.

A fixture is a text file of lines `key value value ...`. A column of the
run-length matrix `R` is stored under `col.<t>` (the posterior after `t`
observations, run lengths `0..`). Long series store a sample of the columns
and the MAP run length of every column.

The fixtures of the multivariate Student-t model have `mv` in their name.
Their `data` holds the observations one after the other, `dims` values each,
and `scale_inv` the inverse scale matrix by rows.

The fixtures of the Normal model with known variance and of the Poisson
model have `normal` and `poisson` in their name.

The fixtures of the offline recursions have `offline` in their name, and
those of the offline multivariate model `offline_mv`, with the scale matrix
`Psi0` under `scale_inv`. Those of the offline Normal model with known
variance and of the offline Poisson model have `offline_normal` and
`offline_poisson`. Those of the two offline models of Xuan and Murphy have
`offline_independent` and `offline_full`, and those of a scalar offline model
on several dimensions `offline_columns`. A row
of segment log likelihoods is stored under `loglik.<a>` (the segments
`data[a:b]` for `b = a + 1 .. n`), the log prior mass of the segment lengths
`1 .. n` under `log_prior`, and a row of the changepoint table under
`pcp.<j>`.

The fixtures of `viterbi_changepoints` have `viterbi` in their name. The most
probable sequence of run lengths is stored under `run_lengths`, one per
prefix of the series, and its log probability under `log_probability`.
"""

import itertools
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from scipy.special import gammaln

from bayesian_changepoint_detection import (
    OnlineChangepointDetector,
    constant_hazard,
    get_map_changepoints,
    offline_changepoint_detection,
    offline_changepoint_marginals,
    offline_likelihoods,
    online_changepoint_detection,
)
from bayesian_changepoint_detection.online_likelihoods import MultivariateT, StudentT
from bayesian_changepoint_detection.priors import const_prior
from benchmarks.workloads import make_data
from tests import _exact_marginals
from tests._reference_bocpd import reference_mv_bocpd
from tests.test_offline_transition_rows import (
    _jumps,
    _log_space_enumeration,
    _wide_table,
)
from tests.test_offline_xuan_murphy_likelihoods import (
    full_covariance_log_marginal,
    independent_features_log_marginal,
    segment_log_marginals,
)
from tests.test_offline_xuan_murphy_likelihoods import series as correlated_series
from tests.test_offline_zero_evidence import MASSES, brute_force_table
from tests.test_studentt_exactness import sequential_log_marginal

FIXTURES = Path(__file__).resolve().parents[1] / "core" / "tests" / "fixtures"

# (alpha, beta, kappa, mu). The second prior has no parameter equal to
# another or to a round number, so a swapped argument cannot go unnoticed.
LIBRARY_PRIOR = (0.1, 0.01, 1.0, 0.0)
BENCHMARK_PRIOR = (0.1, 0.1, 1.0, 0.0)
ODD_PRIOR = (1.5, 0.7, 2.5, -0.4)


def write(name, entries):
    """Write one fixture. `entries` maps a key to a scalar or a sequence;
    float32 arrays are written with 9 significant digits, which identifies
    a float32, everything else with `repr` (17 digits)."""
    lines = [f"# {name}: written by libbcpd/tools/make_fixtures.py, do not edit"]
    for key, value in entries.items():
        array = np.atleast_1d(np.asarray(value))
        if array.dtype == np.float32:
            text = [f"{v:.9g}" for v in array.tolist()]
        elif array.dtype.kind in "iub":
            text = [str(int(v)) for v in array.tolist()]
        else:
            text = [repr(float(v)) for v in array.tolist()]
        lines.append(" ".join([key, *text]))
    (FIXTURES / f"{name}.txt").write_text("\n".join(lines) + "\n")


def prior_entries(prior):
    return dict(zip(("alpha", "beta", "kappa", "mu"), prior))


def sampled(n_obs, every):
    """Columns to store: the first 9, every `every`-th one, and the last."""
    return sorted({t for t in range(n_obs + 1) if t <= 8 or t % every == 0} | {n_obs})


def three_segments(offset, length, seed, shift=3.0):
    rng = np.random.default_rng(seed)
    parts = [rng.normal(level, 1.0, length) for level in (0.0, shift, 0.0)]
    return np.concatenate(parts) + offset


# ---------------------------------------------------------------------------
# Independent mathematics
# ---------------------------------------------------------------------------


def normal_gamma_posterior(segment, prior):
    """Normal-Gamma posterior of a whole segment in closed form (Murphy 2007,
    equations 86 to 89), with no recursion over its observations."""
    alpha, beta, kappa, mu = prior
    n = len(segment)
    if n == 0:
        return alpha, beta, kappa, mu
    mean = float(np.mean(segment))
    scatter = float(np.sum((segment - mean) ** 2))
    return (
        alpha + n / 2,
        beta + scatter / 2 + kappa * n * (mean - mu) ** 2 / (2 * (kappa + n)),
        kappa + n,
        (kappa * mu + n * mean) / (kappa + n),
    )


def log_predictive(x, segment, prior):
    """`ln p(x | segment)` from `scipy.stats.t` (Murphy 2007, equation 110)."""
    alpha, beta, kappa, mu = normal_gamma_posterior(segment, prior)
    scale = math.sqrt(beta * (kappa + 1) / (alpha * kappa))
    return float(stats.t.logpdf(x, df=2 * alpha, loc=mu, scale=scale))


def log_marginal(segment, prior):
    """`ln p(segment)` in closed form (Murphy 2007, equation 95)."""
    alpha0, beta0, kappa0, _ = prior
    alpha, beta, kappa, _ = normal_gamma_posterior(segment, prior)
    return float(
        gammaln(alpha)
        - gammaln(alpha0)
        + alpha0 * math.log(beta0)
        - alpha * math.log(beta)
        + 0.5 * (math.log(kappa0) - math.log(kappa))
        - 0.5 * len(segment) * math.log(2 * math.pi)
    )


def enumerate_run_length_posterior(x, prior, hazard, log_marginal=log_marginal):
    """Column `t` of `R` for every `t`, by summing over all segmentations.

    After each observation the run ends with probability `hazard(r)`, where
    `r` is the run length before that observation, or goes on. A
    segmentation of the first `t` observations is a choice of end or no end
    after each of them. Its probability is the product of those transition
    probabilities and of the marginal likelihood of each segment, the open
    one included. Exponential in `len(x)`.
    """
    columns = [np.array([1.0])]
    for t in range(1, len(x) + 1):
        weights = np.full(t + 1, -np.inf)
        for ends in itertools.product([False, True], repeat=t):
            log_p, start = 0.0, 0
            for i, end in enumerate(ends):
                h = hazard(i - start)
                if h == (0.0 if end else 1.0):
                    log_p = -np.inf
                    break
                log_p += math.log(h) if end else math.log1p(-h)
                if end:
                    log_p += log_marginal(x[start : i + 1], prior)
                    start = i + 1
            else:
                log_p += log_marginal(x[start:t], prior)
                weights[t - start] = np.logaddexp(weights[t - start], log_p)
        weights -= weights.max()
        columns.append(np.exp(weights) / np.exp(weights).sum())
    return columns


def math_fixtures():
    grid = np.concatenate(
        [np.logspace(-3, 7, 61), np.arange(1, 41) / 2, [0.1, 0.6, 1e3 + 0.1]]
    )
    write("math_lgamma", {"x": grid, "lgamma": gammaln(grid)})

    rng = np.random.default_rng(7)
    x = np.concatenate([rng.normal(0.3, 1.0, 6), rng.normal(4.0, 0.5, 6)])
    for label, prior in (("library", LIBRARY_PRIOR), ("odd", ODD_PRIOR)):
        entries = {**prior_entries(prior), "data": x}
        for t in range(len(x)):
            entries[f"logpdf.{t}"] = [
                log_predictive(x[t], x[t - r : t], prior) for r in range(t + 1)
            ]
        write(f"math_predictive_{label}", entries)

    x = x[2:11]  # 9 observations around the change: 2^9 segmentations at most
    for label, hazard in (
        ("constant", lambda r: 0.25),
        ("varying", lambda r: 1.0 / (r + 2)),
    ):
        entries = {**prior_entries(ODD_PRIOR), "data": x}
        columns = enumerate_run_length_posterior(x, ODD_PRIOR, hazard)
        for t, column in enumerate(columns):
            entries[f"col.{t}"] = column
        write(f"math_enumeration_{label}", entries)


# ---------------------------------------------------------------------------
# NumPy references (float64)
# ---------------------------------------------------------------------------


def numpy_reference(x, lam, prior, max_run_length=None):
    """`reference_mv_bocpd` in one dimension. A Normal-Wishart with `nu`
    degrees of freedom and scale `W` on a scalar precision is the Gamma with
    `alpha = nu / 2` and `beta = 1 / (2 W)`."""
    alpha, beta, kappa, mu = prior
    return reference_mv_bocpd(
        np.asarray(x, dtype=np.float64)[:, None],
        lam=lam,
        dof0=2 * alpha,
        kappa0=kappa,
        mu0=np.array([mu]),
        W0=np.array([[1 / (2 * beta)]]),
        max_run_length=max_run_length,
    )


def scaled_reference(x, lam, prior, max_run_length=None):
    """The same recursion with `gammaln` densities divided by their largest
    value at each step, so that it survives a density below the float64
    range. Used where the `scipy` densities of `reference_mv_bocpd`
    underflow, and for long series, where that reference is slow."""
    alpha0, beta0, kappa0, mu0 = prior
    n_obs = len(x)
    R = np.zeros((n_obs + 1, n_obs + 1))
    R[0, 0] = 1.0
    a, b = np.array([alpha0]), np.array([beta0])
    k, m = np.array([kappa0]), np.array([mu0])
    for t in range(n_obs):
        n = len(a)
        scale2 = b * (k + 1) / (a * k)
        log_p = (
            gammaln(a + 0.5)
            - gammaln(a)
            - 0.5 * np.log(2 * np.pi * a * scale2)
            - (a + 0.5) * np.log1p((x[t] - m) ** 2 / (2 * a * scale2))
        )
        p = np.exp(log_p - log_p.max())
        R[1 : n + 1, t + 1] = R[:n, t] * p * (1 - 1 / lam)
        R[0, t + 1] = np.sum(R[:n, t] * p / lam)
        m_new = (k * m + x[t]) / (k + 1)
        b_new = b + k * (x[t] - m) ** 2 / (2 * (k + 1))
        m, k = np.r_[mu0, m_new], np.r_[kappa0, k + 1]
        a, b = np.r_[alpha0, a + 0.5], np.r_[beta0, b_new]
        if max_run_length is not None:
            keep = max_run_length + 1
            R[keep:, t + 1] = 0.0
            m, k, a, b = m[:keep], k[:keep], a[:keep], b[:keep]
        R[:, t + 1] /= R[:, t + 1].sum()
    return R


def matrix_entries(R, columns, prefix="", max_run_length=None):
    """`col.<t>` for the sampled columns and the MAP run length of all."""
    n_obs = R.shape[1] - 1
    limit = n_obs + 1 if max_run_length is None else max_run_length + 1
    entries = {f"{prefix}columns": columns}
    for t in columns:
        entries[f"{prefix}col.{t}"] = R[: min(t + 1, limit), t]
    entries[f"{prefix}map_run_lengths"] = R.argmax(axis=0)
    return entries


def numpy_fixtures():
    lam = 40.0
    x = three_segments(0.0, length=50, seed=0)
    for bound in (None, 1, 5, 20):
        R = numpy_reference(x, lam, LIBRARY_PRIOR, max_run_length=bound)
        name = "numpy_unbounded" if bound is None else f"numpy_bounded_{bound}"
        entries = {**prior_entries(LIBRARY_PRIOR), "lam": lam, "data": x}
        if bound is not None:
            entries["max_run_length"] = bound
        entries.update(matrix_entries(R, sampled(len(x), 10), max_run_length=bound))
        write(name, entries)


# ---------------------------------------------------------------------------
# Torch detectors (float32 state)
# ---------------------------------------------------------------------------


def torch_batch(x, lam, prior):
    alpha, beta, kappa, mu = prior
    R, map_run_lengths = online_changepoint_detection(
        torch.tensor(x, dtype=torch.float64),
        partial(constant_hazard, lam, device="cpu"),
        StudentT(alpha=alpha, beta=beta, kappa=kappa, mu=mu, device="cpu"),
        device="cpu",
    )
    assert torch.equal(map_run_lengths, torch.argmax(R, dim=0))
    return R


def torch_streaming(x, lam, prior, max_run_length=None):
    """The posterior after each observation, as a matrix like `R`."""
    alpha, beta, kappa, mu = prior
    detector = OnlineChangepointDetector(
        partial(constant_hazard, lam, device="cpu"),
        StudentT(alpha=alpha, beta=beta, kappa=kappa, mu=mu, device="cpu"),
        max_run_length=max_run_length,
        device="cpu",
    )
    n_obs = len(x)
    R = np.zeros((n_obs + 1, n_obs + 1), dtype=np.float32)
    R[0, 0] = 1.0
    for t, value in enumerate(torch.tensor(x, dtype=torch.float64)):
        posterior = detector.update(value).numpy()
        R[: len(posterior), t + 1] = posterior
    return R


def torch_case(name, x, lam, prior, every, bound, centered=None):
    """One series through the Torch batch function, the Torch streaming
    class with and without a bound, and the float64 recursion.

    `centered` is the series and prior mean with a large offset removed.
    The float64 recursion runs on it, because at the offset itself float64
    loses the residuals that the comparison is about.
    """
    x = np.asarray(x, dtype=np.float64)
    columns = sampled(len(x), every)
    entries = {**prior_entries(prior), "lam": lam, "data": x, "max_run_length": bound}

    R = torch_batch(x, lam, prior)
    entries.update(matrix_entries(R.numpy(), columns))
    for separation in (0, 5):
        entries[f"map_changepoints.{separation}"] = get_map_changepoints(
            R, min_separation=separation
        ).numpy()

    stream = torch_streaming(x, lam, prior)
    entries["streaming_equals_batch"] = int(np.array_equal(stream, R.numpy()))
    entries.update(matrix_entries(stream, columns, prefix="streaming."))
    bounded = torch_streaming(x, lam, prior, max_run_length=bound)
    entries.update(
        matrix_entries(bounded, columns, prefix="bounded.", max_run_length=bound)
    )

    exact_x, exact_prior = (x, prior) if centered is None else centered
    exact = scaled_reference(exact_x, lam, exact_prior)
    entries.update(matrix_entries(exact, columns, prefix="f64."))
    exact = scaled_reference(exact_x, lam, exact_prior, max_run_length=bound)
    entries.update(
        matrix_entries(exact, columns, prefix="f64.bounded.", max_run_length=bound)
    )
    write(name, entries)


def torch_fixtures():
    # The series and settings of benchmarks/_worker.py: four segments,
    # hazard 1 / (n / 4), the benchmark prior.
    for n_obs in (250, 1000):
        x, _ = make_data(n_obs)
        torch_case(
            f"torch_benchmark_{n_obs}",
            x,
            n_obs / 4,
            BENCHMARK_PRIOR,
            every=n_obs // 5,
            bound=n_obs // 5,
        )
    # The streaming workload: segments of 250, a bound above them.
    x, _ = make_data(1500, segment_length=250)
    torch_case(
        "torch_benchmark_streaming",
        x,
        250.0,
        BENCHMARK_PRIOR,
        every=300,
        bound=400,
    )

    offset = 1e10
    base = three_segments(0.0, length=100, seed=0)
    x = base + offset
    alpha, beta, kappa, _ = LIBRARY_PRIOR
    torch_case(
        "torch_offset_1e10",
        x,
        250.0,
        (alpha, beta, kappa, offset),
        every=50,
        bound=120,
        # x - offset is exact in float64: both are multiples of the spacing
        # of floats near 1e10.
        centered=(x - offset, (alpha, beta, kappa, 0.0)),
    )

    torch_case("torch_length_1", [0.7], 100.0, LIBRARY_PRIOR, every=1, bound=1)
    torch_case(
        "torch_constant", np.full(60, 3.0), 100.0, LIBRARY_PRIOR, every=10, bound=25
    )

    # A confident prior (100 degrees of freedom, scale 0.2) and a jump of
    # 150 scales: every predictive density of the first point after the jump
    # is below exp(-103), the smallest float32. Up to 1.3.1 the Torch
    # posterior was all zeros from that column on.
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.normal(0.0, 0.1, 40), rng.normal(30.0, 0.1, 40)])
    torch_case("torch_underflow", x, 100.0, (50.0, 1.0, 1.0, 0.0), every=10, bound=30)


# ---------------------------------------------------------------------------
# Normal with known variance, and Poisson (online)
# ---------------------------------------------------------------------------

# (variance, mu, prior_variance) and (alpha, beta). No parameter equals
# another or a round number.
NORMAL_ODD_PRIOR = (0.7, -0.4, 2.5)
POISSON_ODD_PRIOR = (1.5, 0.4)


def normal_log_predictive(x, segment, prior):
    """`ln p(x | segment)` from `scipy.stats.norm`, on the posterior of the
    mean after the whole segment in closed form (Murphy 2007, equations 20,
    24 and 36), with no recursion over its observations."""
    variance, mu, prior_variance = prior
    posterior_variance = 1 / (1 / prior_variance + len(segment) / variance)
    mean = posterior_variance * (mu / prior_variance + np.sum(segment) / variance)
    scale = math.sqrt(posterior_variance + variance)
    return float(stats.norm.logpdf(x, loc=mean, scale=scale))


def normal_log_marginal(segment, prior):
    """`ln p(segment)`: the segment is jointly Gaussian with mean `mu` and
    covariance `variance I + prior_variance 1 1^T`."""
    variance, mu, prior_variance = prior
    n = len(segment)
    if n == 0:
        return 0.0
    covariance = variance * np.eye(n) + prior_variance * np.ones((n, n))
    return float(
        stats.multivariate_normal.logpdf(segment, mean=np.full(n, mu), cov=covariance)
    )


def poisson_log_predictive(x, segment, prior):
    """`ln p(x | segment)` from `scipy.stats.nbinom`, on the Gamma posterior
    of the whole segment (Gelman et al. 2013, section 2.6)."""
    alpha, beta = prior
    rate = beta + len(segment)
    return float(stats.nbinom.logpmf(x, alpha + np.sum(segment), rate / (rate + 1)))


def poisson_log_marginal(segment, prior):
    """`ln p(segment)` in closed form: the ratio of the Gamma normalizing
    constants of the prior and of the posterior, over the factorials."""
    alpha, beta = prior
    total, n = float(np.sum(segment)), len(segment)
    return float(
        gammaln(alpha + total)
        - gammaln(alpha)
        + alpha * math.log(beta)
        - (alpha + total) * math.log(beta + n)
        - np.sum(gammaln(np.asarray(segment) + 1.0))
    )


def scalar_fixtures():
    rng = np.random.default_rng(11)
    levels = np.concatenate([rng.normal(0.3, 0.8, 6), rng.normal(4.0, 0.8, 6)])
    counts = np.concatenate([rng.poisson(2.0, 6), rng.poisson(9.0, 6)]).astype(float)
    # At these rates the two lgamma terms of the predictive are near 5e5.
    large_counts = rng.poisson(5e4, 12).astype(float)
    # Counts on both sides of 16, where the crate changes its formula.
    middle_counts = np.array([15, 16, 17, 0, 18, 16, 1, 17, 14, 16, 30, 15.0])
    cases = (
        ("normal", "odd", levels, NORMAL_ODD_PRIOR),
        ("normal", "default", levels, (1.0, 0.0, 1.0)),
        ("poisson", "odd", counts, POISSON_ODD_PRIOR),
        ("poisson", "large", large_counts, POISSON_ODD_PRIOR),
        ("poisson", "middle", middle_counts, POISSON_ODD_PRIOR),
    )
    names = {
        "normal": ("variance", "mu", "prior_variance"),
        "poisson": ("alpha", "beta"),
    }
    predictive = {"normal": normal_log_predictive, "poisson": poisson_log_predictive}
    marginal = {"normal": normal_log_marginal, "poisson": poisson_log_marginal}
    for model, label, x, prior in cases:
        entries = {**dict(zip(names[model], prior)), "data": x}
        for t in range(len(x)):
            entries[f"logpdf.{t}"] = [
                predictive[model](x[t], x[t - r : t], prior) for r in range(t + 1)
            ]
        write(f"math_{model}_predictive_{label}", entries)

    for model, _, x, prior in (cases[0], cases[2]):
        x = x[2:11]  # 9 observations around the change
        for label, hazard in (
            ("constant", lambda r: 0.25),
            ("varying", lambda r: 1.0 / (r + 2)),
        ):
            entries = {**dict(zip(names[model], prior)), "data": x}
            columns = enumerate_run_length_posterior(x, prior, hazard, marginal[model])
            for t, column in enumerate(columns):
                entries[f"col.{t}"] = column
            write(f"math_{model}_enumeration_{label}", entries)


# ---------------------------------------------------------------------------
# Multivariate Student-t (online)
# ---------------------------------------------------------------------------

# (dof, kappa, mu, scale_inv). No parameter equals another or a round number,
# and the matrix is not diagonal.
MV_ODD_PRIOR = (
    4.7,
    2.5,
    np.array([-0.4, 0.3, 1.1]),
    np.array([[1.9, 0.4, -0.3], [0.4, 0.8, 0.2], [-0.3, 0.2, 1.3]]),
)


def mv_default_prior(dims, mu=None):
    """The default prior of the Python class: `dims + 1` degrees of freedom
    and the scale `I / (dims + 1)`, whose inverse is `(dims + 1) I`."""
    mu = np.zeros(dims) if mu is None else np.asarray(mu, dtype=np.float64)
    return (dims + 1.0, 1.0, mu, (dims + 1.0) * np.eye(dims))


def mv_prior_entries(prior):
    dof, kappa, mu, scale_inv = prior
    return {
        "dims": len(mu),
        "dof": dof,
        "kappa": kappa,
        "mu": mu,
        "scale_inv": scale_inv.ravel(),
    }


def mv_log_predictive(x, segment, prior):
    """`ln p(x | segment)` from `scipy.stats.multivariate_t`, on the
    Normal-Wishart posterior of the whole segment in closed form (Murphy
    2007, equations 251 to 254 and 258), with no recursion over its
    observations."""
    dof, kappa, mu, scale_inv = prior
    n, dims = len(segment), len(mu)
    if n:
        mean = segment.mean(axis=0)
        centered = segment - mean
        scale_inv = (
            scale_inv
            + centered.T @ centered
            + kappa * n / (kappa + n) * np.outer(mean - mu, mean - mu)
        )
        mu = (kappa * mu + n * mean) / (kappa + n)
        kappa, dof = kappa + n, dof + n
    df = dof - dims + 1
    shape = scale_inv * (kappa + 1) / (kappa * df)
    return float(stats.multivariate_t.logpdf(x, loc=mu, shape=shape, df=df))


def mv_exact_log_marginal(segment, prior):
    """`ln p(segment)` with the sums and determinants in exact rational
    arithmetic (`tests/_exact_marginals.py`)."""
    if len(segment) == 0:
        return 0.0
    dof, kappa, mu, scale_inv = prior
    return _exact_marginals.multivariate_t(
        np.asarray(segment).tolist(), kappa, dof, mu.tolist(), scale_inv.tolist()
    )


def mv_two_regimes(dims, length, seed, shift=3.0):
    """Two segments of correlated Gaussian vectors, the second one shifted."""
    rng = np.random.default_rng(seed)
    mixing = np.eye(dims) + 0.4 * rng.standard_normal((dims, dims))
    noise = rng.standard_normal((2 * length, dims)) @ mixing.T
    noise[length:] += shift
    return noise


def mv_torch_model(prior):
    dof, kappa, mu, scale_inv = prior
    return MultivariateT(
        dims=len(mu),
        dof=dof,
        kappa=kappa,
        mu=torch.tensor(mu, dtype=torch.float64),
        scale=torch.tensor(np.linalg.inv(scale_inv), dtype=torch.float64),
        device="cpu",
    )


def mv_torch_streaming(x, lam, prior, max_run_length=None):
    """The posterior after each observation, as a matrix like `R`."""
    detector = OnlineChangepointDetector(
        partial(constant_hazard, lam, device="cpu"),
        mv_torch_model(prior),
        max_run_length=max_run_length,
        device="cpu",
    )
    n_obs = len(x)
    R = np.zeros((n_obs + 1, n_obs + 1), dtype=np.float32)
    R[0, 0] = 1.0
    for t, row in enumerate(torch.tensor(x, dtype=torch.float64)):
        posterior = detector.update(row).numpy()
        R[: len(posterior), t + 1] = posterior
    return R


def mv_torch_case(name, x, lam, prior, every, bound, centered=None):
    """`torch_case` for the multivariate model. The float64 reference is
    `reference_mv_bocpd`, whose densities come from scipy. `centered` is the
    series and the prior mean with a large offset removed."""
    columns = sampled(len(x), every)
    # The inverse scale matrix as the Torch class holds it, in float32. Both
    # backends and the reference start from it.
    scale_inv = mv_torch_model(prior).scale_inv0.double().numpy()
    prior = (*prior[:3], scale_inv)
    entries = {**mv_prior_entries(prior), "lam": lam, "max_run_length": bound}
    entries["data"] = x.ravel()

    R, _ = online_changepoint_detection(
        torch.tensor(x, dtype=torch.float64),
        partial(constant_hazard, lam, device="cpu"),
        mv_torch_model(prior),
        device="cpu",
    )
    entries.update(matrix_entries(R.numpy(), columns))
    stream = mv_torch_streaming(x, lam, prior)
    entries["streaming_equals_batch"] = int(np.array_equal(stream, R.numpy()))
    bounded = mv_torch_streaming(x, lam, prior, max_run_length=bound)
    entries.update(
        matrix_entries(bounded, columns, prefix="bounded.", max_run_length=bound)
    )

    dof, kappa, mu, _ = prior
    exact_x, exact_mu = (x, mu) if centered is None else centered
    for prefix, limit in (("f64.", None), ("f64.bounded.", bound)):
        exact = reference_mv_bocpd(
            exact_x,
            lam,
            dof,
            kappa,
            exact_mu,
            np.linalg.inv(scale_inv),
            max_run_length=limit,
        )
        entries.update(matrix_entries(exact, columns, prefix, max_run_length=limit))
    write(name, entries)


def multivariate_fixtures():
    x = mv_two_regimes(dims=3, length=6, seed=21)
    for label, prior in (("default", mv_default_prior(3)), ("odd", MV_ODD_PRIOR)):
        entries = {**mv_prior_entries(prior), "data": x.ravel()}
        for t in range(len(x)):
            entries[f"logpdf.{t}"] = [
                mv_log_predictive(x[t], x[t - r : t], prior) for r in range(t + 1)
            ]
        write(f"math_mv_predictive_{label}", entries)

    # 8 observations around the change: 2^8 segmentations at most.
    x = x[2:10, :2]
    prior = tuple(
        part if np.ndim(part) == 0 else part[(slice(2),) * np.ndim(part)]
        for part in MV_ODD_PRIOR
    )
    for label, hazard in (
        ("constant", lambda r: 0.25),
        ("varying", lambda r: 1.0 / (r + 2)),
    ):
        entries = {**mv_prior_entries(prior), "data": x.ravel()}
        columns = enumerate_run_length_posterior(
            x, prior, hazard, log_marginal=mv_exact_log_marginal
        )
        for t, column in enumerate(columns):
            entries[f"col.{t}"] = column
        write(f"math_mv_enumeration_{label}", entries)

    # Log predictive densities as differences of exact marginals, far from
    # zero, with the prior mean at 0 and at the data.
    base = mv_two_regimes(dims=2, length=15, seed=22)
    steps = [0, 1, 2, 7, 19, 29]
    for offset in (1e4, 1e6, 1e8, 1e10):
        data = base + offset
        for label, mu in (("zero", 0.0), ("data", offset)):
            prior = mv_default_prior(2, mu=[mu, mu])
            entries = {**mv_prior_entries(prior), "data": data.ravel(), "steps": steps}
            for t in steps:
                entries[f"logpdf.{t}"] = [
                    mv_exact_log_marginal(data[t - r : t + 1], prior)
                    - mv_exact_log_marginal(data[t - r : t], prior)
                    for r in range(t + 1)
                ]
            write(f"math_mv_exact_{offset:.0e}_{label}".replace("+", ""), entries)

    # The 5-D series of benchmarks/_worker.py, and the default prior.
    n_obs = 240
    x, _ = make_data(n_obs, dims=5)
    mv_torch_case(
        "torch_mv_benchmark_240",
        x,
        n_obs / 4,
        mv_default_prior(5),
        every=n_obs // 4,
        bound=n_obs // 4,
    )
    offset = 1e6
    base = mv_two_regimes(dims=2, length=60, seed=23)
    mv_torch_case(
        "torch_mv_offset_1e6",
        base + offset,
        60.0,
        mv_default_prior(2, mu=[offset, offset]),
        every=30,
        bound=40,
        # base + offset - offset differs from base by the rounding at 1e6,
        # so the reference runs on the series that the backends center.
        centered=((base + offset) - offset, np.zeros(2)),
    )
    mv_torch_case(
        "torch_mv_one_dimension",
        mv_two_regimes(dims=1, length=20, seed=24),
        30.0,
        (2 * 0.7, 2.0, np.array([0.3]), np.array([[2 * 0.4]])),
        every=10,
        bound=12,
    )


# ---------------------------------------------------------------------------
# Offline recursions (float64)
# ---------------------------------------------------------------------------


def log_prior_entries(mass, n):
    return [
        math.log(m) if (m := mass(length)) > 0 else -math.inf
        for length in range(1, n + 1)
    ]


def loglik_entries(n, loglik):
    return {
        f"loglik.{a}": [loglik[a, b] for b in range(a + 1, n + 1)] for a in range(n)
    }


# The noise of the series of `distant_regimes`, by fixture name.
DISTANT_REGIMES = {"constant": 0.0, "quiet": 1e-3, "noisy": 1.0}


def distant_regimes(noise):
    """20 observations near 0, then 20 near 1e8, as a list."""
    generator = torch.Generator().manual_seed(3)
    data = noise * torch.randn(40, generator=generator, dtype=torch.float64)
    data[20:] += 1e8
    return data.tolist()


def offline_math_fixtures():
    # Segment marginal likelihoods by the chain rule of `scipy.stats.t`
    # one-step predictives, which shares no formula with the closed form.
    rng = np.random.default_rng(11)
    x = np.concatenate([rng.normal(0.3, 1.0, 14), rng.normal(4.0, 0.5, 14)])
    n = len(x)
    chain = {
        (a, b): sequential_log_marginal(x[a:b], *ODD_PRIOR)
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    write(
        "math_offline_segments",
        {**prior_entries(ODD_PRIOR), "data": x, **loglik_entries(n, chain)},
    )

    # The same marginals from exact rational sufficient statistics, at the
    # offsets and segments of tests/test_offline_large_offsets.py, with the
    # prior mean at 0 and at the data.
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(60, generator=generator, dtype=torch.float64)
    for offset in (1e4, 1e6, 1e8, 1e10):
        data = (base + offset).tolist()
        for label, mu in (("zero", 0.0), ("data", offset)):
            entries = {**prior_entries((1.0, 1.0, 1.0, mu)), "data": data}
            entries["starts"] = [0, 10, 55]
            for a in entries["starts"]:
                entries[f"loglik.{a}"] = [
                    _exact_marginals.student_t(data[a:b], 1.0, 1.0, 1.0, mu)
                    for b in range(a + 1, len(data) + 1)
                ]
            write(f"math_offline_exact_{offset:.0e}_{label}".replace("+", ""), entries)

    # A regime at 1e8 next to one at 0, the shape of the series of
    # tests/test_offline_distant_regimes.py with other draws. A scatter taken as a difference
    # of prefix sums loses every digit of the noise here.
    for label, noise in DISTANT_REGIMES.items():
        data = distant_regimes(noise)
        entries = {**prior_entries((1.0, 1.0, 1.0, 0.0)), "data": data}
        entries["starts"] = [0, 15, 20, 39]
        for a in entries["starts"]:
            entries[f"loglik.{a}"] = [
                _exact_marginals.student_t(data[a:b], 1.0, 1.0, 1.0, 0.0)
                for b in range(a + 1, len(data) + 1)
            ]
        write(f"math_offline_exact_regimes_{label}", entries)

    # The whole posterior by enumeration of all segmentations of 9 points
    # around a change, with scipy chain-rule likelihoods.
    x = x[9:18]
    n = len(x)
    chain = {
        (a, b): sequential_log_marginal(x[a:b], *ODD_PRIOR)
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    for prior_name, make_mass in MASSES.items():
        mass = make_mass(n)
        table, evidence = brute_force_table(n, chain, mass)
        entries = {
            **prior_entries(ODD_PRIOR),
            "data": x,
            "log_prior": log_prior_entries(mass, n),
            "log_evidence": math.log(evidence),
        }
        entries.update({f"pcp.{j}": row for j, row in enumerate(table)})
        write(f"math_offline_enumeration_{prior_name}", entries)

    # Tabulated likelihoods spread over tens of nats, some impossible, as in
    # tests/test_offline_transition_rows.py. The Rust tests send each table
    # through the row products with several sets of constants.
    n = 9
    for prior_name, make_mass in MASSES.items():
        mass = make_mass(n)
        for impossible in (0.0, 0.25):
            for seed in range(4):
                loglik = _wide_table(n, seed, impossible)
                table, _ = brute_force_table(n, loglik, mass)
                entries = {
                    "observations": n,
                    "log_prior": log_prior_entries(mass, n),
                    **loglik_entries(n, loglik),
                }
                entries.update({f"pcp.{j}": row for j, row in enumerate(table)})
                kind = "impossible" if impossible else "possible"
                write(f"math_offline_table_{prior_name}_{kind}_{seed}", entries)

    # Likelihoods so spread out that much of the table is below exp(-745).
    # The enumeration is in log space, and so are the stored rows.
    rng = np.random.default_rng(0)
    loglik = {
        (a, b): float(-rng.random() * 300 * (b - a))
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    mass = MASSES["geometric"](n)
    expected = _log_space_enumeration(n, loglik, mass)
    assert (expected < -745).sum() > 10
    entries = {
        "observations": n,
        "log_prior": log_prior_entries(mass, n),
        **loglik_entries(n, loglik),
    }
    entries.update({f"log_pcp.{j}": row for j, row in enumerate(expected)})
    write("math_offline_table_deep", entries)


def offline_torch_fixtures():
    # Level shifts of 300 standard deviations: segments across them are
    # below exp(-600), and thousands of entries of the table below exp(-745).
    # 450 points is above the size from which Torch takes the row products.
    n = 450
    data = _jumps(n, seed=1)
    prior = partial(const_prior, p=1.0 / (n + 1))
    Q, P, Pcp = offline_changepoint_detection(
        data, prior, offline_likelihoods.StudentT(device="cpu"), device="cpu"
    )
    marginals = offline_changepoint_marginals(
        data, prior, offline_likelihoods.StudentT(device="cpu"), device="cpu"
    )
    assert int((Pcp[torch.isfinite(Pcp)] < -745).sum()) > 1000
    rows = [0, 1, 2, 3, 5, 8, 40, 150]
    starts = [0, 89, 200, 449]
    entries = {
        **prior_entries((1.0, 1.0, 1.0, 0.0)),
        "data": data.numpy(),
        "log_prior": [prior(length) for length in range(1, n + 1)],
        "q": Q.numpy(),
        "marginals": marginals.numpy(),
        "starts": starts,
        "rows": rows,
        "finite": torch.isfinite(Pcp).sum(dim=1).numpy(),
    }
    entries.update({f"loglik.{a}": P[a, a:].numpy() for a in starts})
    entries.update({f"pcp.{j}": Pcp[j].numpy() for j in rows})
    # The marginal likelihoods of the same segments from exact sums, to tell
    # which side a difference comes from.
    values = data.tolist()
    for a in starts[1:]:
        entries[f"exact.{a}"] = [
            _exact_marginals.student_t(values[a:b], 1.0, 1.0, 1.0, 0.0)
            for b in range(a + 1, n + 1)
        ]
    write("torch_offline_jumps", entries)


def offline_multivariate_fixtures():
    # Segment marginal likelihoods by the chain rule of
    # `scipy.stats.multivariate_t` one-step predictives, each on the
    # posterior of the observations before it in closed form.
    def chain_rule(x, prior):
        return {
            (a, b): sum(mv_log_predictive(x[i], x[a:i], prior) for i in range(a, b))
            for a in range(len(x))
            for b in range(a + 1, len(x) + 1)
        }

    x = mv_two_regimes(dims=3, length=10, seed=31)
    write(
        "math_offline_mv_segments",
        {
            **mv_prior_entries(MV_ODD_PRIOR),
            "data": x.ravel(),
            **loglik_entries(len(x), chain_rule(x, MV_ODD_PRIOR)),
        },
    )

    def exact_rows(data, prior, starts):
        entries = {**mv_prior_entries(prior), "data": data.ravel(), "starts": starts}
        for a in starts:
            entries[f"loglik.{a}"] = [
                mv_exact_log_marginal(data[a:b], prior)
                for b in range(a + 1, len(data) + 1)
            ]
        return entries

    # The same marginals from exact rational sufficient statistics, on the
    # series, offsets and starts of tests/test_offline_large_offsets.py.
    generator = torch.Generator().manual_seed(1)
    base = torch.randn((60, 2), generator=generator, dtype=torch.float64).numpy()
    for offset in (1e4, 1e6, 1e8, 1e10):
        for label, mu in (("zero", 0.0), ("data", offset)):
            entries = exact_rows(
                base + offset, mv_default_prior(2, mu=[mu, mu]), [0, 10, 55]
            )
            name = f"math_offline_mv_exact_{offset:.0e}_{label}".replace("+", "")
            write(name, entries)

    # A regime at 1e8 next to one at 0. A scatter matrix taken as a
    # difference of prefix sums is indefinite to rounding here.
    rng = np.random.default_rng(32)
    for label, noise in (("constant", 0.0), ("quiet", 1e-3), ("noisy", 1.0)):
        data = noise * rng.standard_normal((40, 2))
        data[20:] += 1e8
        entries = exact_rows(data, mv_default_prior(2), [0, 15, 20, 39])
        write(f"math_offline_mv_exact_regimes_{label}", entries)

    # The whole posterior by enumeration of all segmentations of 9 points
    # around a change, with scipy chain-rule likelihoods.
    x = x[6:15, :2]
    n = len(x)
    prior = tuple(
        part if np.ndim(part) == 0 else part[(slice(2),) * np.ndim(part)]
        for part in MV_ODD_PRIOR
    )
    chain = chain_rule(x, prior)
    for prior_name, make_mass in MASSES.items():
        mass = make_mass(n)
        table, evidence = brute_force_table(n, chain, mass)
        entries = {
            **mv_prior_entries(prior),
            "data": x.ravel(),
            "log_prior": log_prior_entries(mass, n),
            "log_evidence": math.log(evidence),
        }
        entries.update({f"pcp.{j}": row for j, row in enumerate(table)})
        write(f"math_offline_mv_enumeration_{prior_name}", entries)


def offline_scalar_fixtures():
    # Normal with known variance and Poisson. Segment marginal likelihoods by
    # the chain rule of `scipy.stats.norm` and `scipy.stats.nbinom` one-step
    # predictives, each on the posterior of the observations before it in
    # closed form.
    def chain_rule(x, prior, log_predictive):
        return {
            (a, b): sum(log_predictive(x[i], x[a:i], prior) for i in range(a, b))
            for a in range(len(x))
            for b in range(a + 1, len(x) + 1)
        }

    rng = np.random.default_rng(41)
    levels = np.concatenate([rng.normal(0.3, 1.0, 14), rng.normal(4.0, 0.5, 14)])
    # Counts of 0 and totals on both sides of 16, where the crate changes
    # its formula for the difference of two lgamma values.
    counts = np.concatenate([rng.poisson(0.7, 14), rng.poisson(9.0, 14)]).astype(float)
    cases = {
        "normal": (
            levels,
            NORMAL_ODD_PRIOR,
            ("variance", "mu", "prior_variance"),
            normal_log_predictive,
        ),
        "poisson": (
            counts,
            POISSON_ODD_PRIOR,
            ("alpha", "beta"),
            poisson_log_predictive,
        ),
    }
    for model, (x, prior, names, log_predictive) in cases.items():
        chain = chain_rule(x, prior, log_predictive)
        entries = {**dict(zip(names, prior)), "data": x}
        write(
            f"math_offline_{model}_segments",
            {**entries, **loglik_entries(len(x), chain)},
        )

        # The whole posterior by enumeration of all segmentations of 9
        # points around the change, with the chain-rule likelihoods.
        x = x[9:18]
        n = len(x)
        chain = chain_rule(x, prior, log_predictive)
        for prior_name, make_mass in MASSES.items():
            mass = make_mass(n)
            table, evidence = brute_force_table(n, chain, mass)
            entries = {
                **dict(zip(names, prior)),
                "data": x,
                "log_prior": log_prior_entries(mass, n),
                "log_evidence": math.log(evidence),
            }
            entries.update({f"pcp.{j}": row for j, row in enumerate(table)})
            write(f"math_offline_{model}_enumeration_{prior_name}", entries)

    def exact_rows(data, names, prior, exact, starts=(0, 10, 55)):
        entries = {**dict(zip(names, prior)), "data": data, "starts": list(starts)}
        for a in entries["starts"]:
            entries[f"loglik.{a}"] = [
                exact(data[a:b], *prior) for b in range(a + 1, len(data) + 1)
            ]
        return entries

    # The same marginals at the offsets of tests/test_offline_large_offsets.py
    # and on its series. The Normal ones are from exact rational sufficient
    # statistics, with the prior mean at 0 and at the data.
    generator = torch.Generator().manual_seed(6)
    base = torch.randn(60, generator=generator, dtype=torch.float64)
    names = cases["normal"][2]
    for offset in (1e4, 1e6, 1e8, 1e10):
        data = (base + offset).tolist()
        for label, mu in (("zero", 0.0), ("data", offset)):
            entries = exact_rows(
                data, names, (1.0, mu, 1.0), _exact_marginals.normal_known_variance
            )
            name = f"math_offline_normal_exact_{offset:.0e}_{label}".replace("+", "")
            write(name, entries)

    # A regime at 1e8 next to one at 0.
    for label, noise in DISTANT_REGIMES.items():
        entries = exact_rows(
            distant_regimes(noise),
            names,
            (1.0, 0.0, 1.0),
            _exact_marginals.normal_known_variance,
            starts=(0, 15, 20, 39),
        )
        write(f"math_offline_normal_exact_regimes_{label}", entries)

    # The Poisson ones are from 60-digit arithmetic.
    generator = torch.Generator().manual_seed(7)
    base = torch.poisson(torch.full((60,), 5.0), generator=generator).double()
    names = cases["poisson"][2]
    for offset in (0.0, 1e4, 1e6, 1e8, 1e10):
        data = (base + offset).tolist()
        entries = exact_rows(data, names, (1.0, 0.1), _exact_marginals.poisson)
        write(f"math_offline_poisson_exact_{offset:.0e}".replace("+", ""), entries)
    # A prior shape of 1e6: lgamma(alpha + S) and lgamma(alpha) are near
    # 1.3e7, and their difference is not.
    entries = exact_rows(base.tolist(), names, (1e6, 2e5), _exact_marginals.poisson)
    write("math_offline_poisson_exact_large_alpha", entries)


def offline_xuan_murphy_fixtures():
    # The two models of Xuan and Murphy (2007), whose prior scale is the
    # variance of the segment. References, per model: the chain rule of
    # scipy one-step predictives (tests/test_offline_xuan_murphy_likelihoods.py)
    # and exact rational sufficient statistics (tests/_exact_marginals.py).
    models = {
        "independent": (
            independent_features_log_marginal,
            _exact_marginals.independent_features,
        ),
        "full": (full_covariance_log_marginal, _exact_marginals.full_covariance),
    }

    def exact_rows(data, exact, starts):
        entries = {"dims": data.shape[1], "data": data.ravel(), "starts": starts}
        for a in starts:
            entries[f"loglik.{a}"] = [
                exact(data[a:b].tolist()) for b in range(a + 1, len(data) + 1)
            ]
        return entries

    def torch_series(dims, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.randn((60, dims), generator=generator, dtype=torch.float64).numpy()

    for model, (chain_rule, exact) in models.items():
        # With one dimension every segment of one observation has the floor
        # of the prior variance.
        for label, dims in (("segments", 3), ("segments_one_dimension", 1)):
            x = correlated_series(20, dims, seed=31)
            loglik = segment_log_marginals(x, chain_rule)
            entries = {
                "dims": dims,
                "data": x.ravel(),
                **loglik_entries(len(x), loglik),
            }
            write(f"math_offline_{model}_{label}", entries)

        # The series, offsets and starts of tests/test_offline_large_offsets.py.
        base = torch_series(*((3, 2) if model == "independent" else (2, 3)))
        for offset in (1e4, 1e6, 1e8, 1e10):
            name = f"math_offline_{model}_exact_{offset:.0e}".replace("+", "")
            write(name, exact_rows(base + offset, exact, [0, 10, 55]))
        # Dimensions at very different locations.
        data = torch_series(3, 4)[:40] + np.array([1e8, -1e8, 5.0])
        write(
            f"math_offline_{model}_exact_dimension_offsets",
            exact_rows(data, exact, [0, 5]),
        )
        # A regime at 1e8 next to one at 0, and a constant one, whose prior
        # variance is the floor.
        rng = np.random.default_rng(32)
        for label, noise in (("constant", 0.0), ("quiet", 1e-3), ("noisy", 1.0)):
            data = noise * rng.standard_normal((40, 2))
            data[20:] += 1e8
            write(
                f"math_offline_{model}_exact_regimes_{label}",
                exact_rows(data, exact, [0, 15, 20, 39]),
            )

        # The whole posterior by enumeration of all segmentations of 9
        # points, with the chain-rule likelihoods.
        x = correlated_series(9, 2, seed=7)
        n = len(x)
        loglik = segment_log_marginals(x, chain_rule)
        for prior_name, make_mass in MASSES.items():
            mass = make_mass(n)
            table, evidence = brute_force_table(n, loglik, mass)
            entries = {
                "dims": 2,
                "data": x.ravel(),
                "log_prior": log_prior_entries(mass, n),
                "log_evidence": math.log(evidence),
            }
            entries.update({f"pcp.{j}": row for j, row in enumerate(table)})
            write(f"math_offline_{model}_enumeration_{prior_name}", entries)


def offline_column_fixtures():
    # A scalar model on 3 dimensions: the sum of the chain-rule likelihoods
    # of the dimensions, each from the scipy one-step predictives above.
    rng = np.random.default_rng(43)
    n, dims = 20, 3
    levels = rng.normal(0.3, 1.0, (n, dims))
    levels[n // 2 :] += rng.normal(3.0, 1.0, dims)
    counts = rng.poisson(np.where(np.arange(n)[:, None] < n // 2, 0.7, 9.0), (n, dims))
    cases = {
        "student_t": (
            levels,
            ODD_PRIOR,
            ("alpha", "beta", "kappa", "mu"),
            log_predictive,
        ),
        "normal": (
            levels,
            NORMAL_ODD_PRIOR,
            ("variance", "mu", "prior_variance"),
            normal_log_predictive,
        ),
        "poisson": (
            counts.astype(float),
            POISSON_ODD_PRIOR,
            ("alpha", "beta"),
            poisson_log_predictive,
        ),
    }
    for model, (x, prior, names, predictive) in cases.items():
        loglik = {
            (a, b): sum(
                predictive(x[i, k], x[a:i, k], prior)
                for i in range(a, b)
                for k in range(dims)
            )
            for a in range(n)
            for b in range(a + 1, n + 1)
        }
        entries = {**dict(zip(names, prior)), "dims": dims, "data": x.ravel()}
        write(f"math_offline_columns_{model}", {**entries, **loglik_entries(n, loglik)})


# ---------------------------------------------------------------------------
# The most probable run-length path
# ---------------------------------------------------------------------------


def enumerate_map_run_lengths(x, prior, hazard, log_marginal=log_marginal):
    """The most probable sequence of run lengths, its log probability, and
    the gap to the second one, over all segmentations.

    A segmentation is a choice of end or no end after each observation, the
    last one included, as in `enumerate_run_length_posterior`. Its
    probability is the product of the transition probabilities and of the
    marginal likelihood of each segment. Exponential in `len(x)`.
    """
    scored = []
    for ends in itertools.product([False, True], repeat=len(x)):
        log_p, start, run_lengths = 0.0, 0, [0]
        for i, end in enumerate(ends):
            h = hazard(i - start)
            log_p += math.log(h) if end else math.log1p(-h)
            if end:
                log_p += log_marginal(x[start : i + 1], prior)
                start = i + 1
            run_lengths.append(i + 1 - start)
        log_p += log_marginal(x[start:], prior)
        scored.append((log_p, run_lengths))
    scored.sort(key=lambda entry: entry[0], reverse=True)
    (best, run_lengths), (second, _) = scored[:2]
    return run_lengths, best, best - second


def viterbi_fixtures():
    rng = np.random.default_rng(31)
    # 10 observations in three regimes: 2^10 segmentations.
    levels = np.concatenate(
        [rng.normal(0.3, 0.5, 4), rng.normal(5.0, 0.5, 3), rng.normal(-2.0, 0.5, 3)]
    )
    counts = np.concatenate(
        [rng.poisson(2.0, 4), rng.poisson(40.0, 3), rng.poisson(9.0, 3)]
    ).astype(float)
    vectors = np.concatenate(
        [rng.normal(0.3, 0.5, (4, 2)), rng.normal(5.0, 0.5, (3, 2))]
        + [rng.normal(-2.0, 0.5, (3, 2))]
    )
    mv_prior = tuple(
        part if np.ndim(part) == 0 else part[(slice(2),) * np.ndim(part)]
        for part in MV_ODD_PRIOR
    )
    cases = (
        ("student_t", levels, ODD_PRIOR, prior_entries, log_marginal),
        (
            "normal",
            levels,
            NORMAL_ODD_PRIOR,
            lambda prior: dict(zip(("variance", "mu", "prior_variance"), prior)),
            normal_log_marginal,
        ),
        (
            "poisson",
            counts,
            POISSON_ODD_PRIOR,
            lambda prior: dict(zip(("alpha", "beta"), prior)),
            poisson_log_marginal,
        ),
        ("mv", vectors, mv_prior, mv_prior_entries, mv_exact_log_marginal),
    )
    for model, x, prior, entries_of, marginal in cases:
        for label, hazard in (
            ("constant", lambda r: 0.25),
            ("varying", lambda r: 1.0 / (r + 2)),
            # Above 1/2: the path ends with a changepoint after the last
            # observation.
            ("frequent", lambda r: 0.75),
        ):
            run_lengths, best, gap = enumerate_map_run_lengths(
                x, prior, hazard, marginal
            )
            # A tie that rounding could turn would make the fixture fragile.
            assert gap > 1e-3, (model, label, gap)
            entries = {
                **entries_of(prior),
                "data": x.ravel(),
                "run_lengths": np.array(run_lengths),
                "log_probability": best,
            }
            write(f"math_viterbi_{model}_{label}", entries)


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for stale in FIXTURES.glob("*.txt"):
        stale.unlink()
    math_fixtures()
    numpy_fixtures()
    torch_fixtures()
    scalar_fixtures()
    multivariate_fixtures()
    offline_math_fixtures()
    offline_torch_fixtures()
    offline_multivariate_fixtures()
    offline_scalar_fixtures()
    offline_xuan_murphy_fixtures()
    offline_column_fixtures()
    viterbi_fixtures()
    files = sorted(FIXTURES.glob("*.txt"))
    total = sum(f.stat().st_size for f in files)
    print(f"wrote {len(files)} fixtures, {total / 1024:.0f} KiB, to {FIXTURES}")


if __name__ == "__main__":
    main()
