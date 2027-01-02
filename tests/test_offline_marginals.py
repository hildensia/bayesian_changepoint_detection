"""
``offline_changepoint_marginals``: the posterior probability of a changepoint
at each index, from one backward and one forward pass.

The ``math`` tests compare it with a brute-force posterior that shares no
code with the library: every one of the ``2**(n-1)`` segmentations of a short
series is enumerated, its prior probability is written out from the model
definition (Fearnhead 2006, section 2: i.i.d. segment lengths with mass
``g``, the last one only known to be at least as long as observed) with the
mass functions typed in here, and its likelihood is the product of segment
marginals from ``tests/_exact_marginals.py`` (closed forms on exact rational
sufficient statistics). The ``behavior`` tests pin the relation to
``offline_changepoint_detection`` (``exp(Pcp).sum(0)``) and the contract.
"""

import itertools
import math
import warnings
from functools import partial

import numpy as np
import pytest
import torch

import bayesian_changepoint_detection.torch.bayesian_models as bayesian_models
from bayesian_changepoint_detection import (
    offline_changepoint_detection,
    offline_changepoint_marginals,
)
from bayesian_changepoint_detection import offline_likelihoods as off
from bayesian_changepoint_detection.priors import (
    const_prior,
    geometric_prior,
    negative_binomial_prior,
)
from tests import _exact_marginals as exact

# --------------------------------------------------------------------------
# Independent reference
# --------------------------------------------------------------------------


def brute_force_marginals(n, segment_loglik, mass):
    """P(a segment ends at t | data) for t = 0 .. n-2 by enumeration.

    ``segment_loglik(a, b)`` is the log marginal likelihood of ``data[a:b]``
    as one segment, ``mass(l)`` the prior probability of a segment of length
    ``l`` (0 where impossible). Everything is summed in probability space
    with ``math.fsum``; no recursion, no log-sum-exp.
    """
    loglik = {
        (a, b): segment_loglik(a, b) for a in range(n) for b in range(a + 1, n + 1)
    }
    joint_by_cut = [[] for _ in range(n - 1)]
    joint_all = []
    for cuts in itertools.product([False, True], repeat=n - 1):
        ends = [t + 1 for t in range(n - 1) if cuts[t]] + [n]
        starts = [0] + ends[:-1]
        prior = 1.0
        for a, b in zip(starts[:-1], ends[:-1]):
            prior *= mass(b - a)
        last = n - starts[-1]
        prior *= 1.0 - math.fsum(mass(i) for i in range(1, last))
        joint = prior * math.exp(math.fsum(loglik[a, b] for a, b in zip(starts, ends)))
        joint_all.append(joint)
        for t in range(n - 1):
            if cuts[t]:
                joint_by_cut[t].append(joint)
    evidence = math.fsum(joint_all)
    return np.array([math.fsum(js) / evidence for js in joint_by_cut])


def _masses(n):
    """Prior mass functions typed in from their definitions, by name."""
    p_const = 1.0 / (n + 1)
    return {
        "const": lambda length: p_const,
        "geometric": lambda length: 0.3 * 0.7 ** (length - 1),
        # negative binomial, k = 2, p = 0.4: C(l-1, 1) p^2 (1-p)^(l-2)
        "negative_binomial": lambda length: (
            (length - 1) * 0.4**2 * 0.6 ** (length - 2) if length >= 2 else 0.0
        ),
    }


def _log_prior(mass):
    """The same mass function as a ``prior_function`` (log space)."""

    def prior(length):
        value = mass(length)
        return math.log(value) if value > 0 else float("-inf")

    return prior


def _univariate(n, seed, offset=0.0):
    gen = torch.Generator().manual_seed(seed)
    data = torch.randn(n, generator=gen, dtype=torch.float64)
    data[n // 2 :] += 3.0
    return data + offset


def _multivariate(n, seed, dims=2):
    gen = torch.Generator().manual_seed(seed)
    data = torch.randn(n, dims, generator=gen, dtype=torch.float64)
    data[n // 2 :, 1] += 3.0
    return data


def _counts(n, seed):
    gen = torch.Generator().manual_seed(seed)
    rate = torch.full((n,), 2.0)
    rate[n // 2 :] = 9.0
    return torch.poisson(rate, generator=gen).double()


PSI0 = [[3.0, 0.0], [0.0, 3.0]]  # MultivariateT default for d = 2: dof0 * I

# name -> (likelihood factory, data factory, reference segment log marginal)
MODELS = {
    "student_t": (
        lambda: off.StudentT(device="cpu"),
        _univariate,
        lambda seg: exact.student_t(seg, 1.0, 1.0, 1.0, 0.0),
    ),
    "student_t_2d": (
        lambda: off.StudentT(device="cpu"),
        _multivariate,
        lambda seg: exact.student_t(seg, 1.0, 1.0, 1.0, 0.0),
    ),
    "normal_known_variance": (
        lambda: off.NormalKnownVariance(device="cpu"),
        _univariate,
        lambda seg: exact.normal_known_variance(seg, 1.0, 0.0, 1.0),
    ),
    "poisson": (
        lambda: off.Poisson(alpha0=1.0, beta0=0.1, device="cpu"),
        _counts,
        lambda seg: exact.poisson(seg, 1.0, 0.1),
    ),
    "multivariate_t": (
        lambda: off.MultivariateT(device="cpu"),
        _multivariate,
        lambda seg: exact.multivariate_t(seg, 1.0, 3.0, [0.0, 0.0], PSI0),
    ),
    "independent_features": (
        lambda: off.IndependentFeaturesLikelihood(device="cpu"),
        _multivariate,
        exact.independent_features,
    ),
    "full_covariance": (
        lambda: off.FullCovarianceLikelihood(device="cpu"),
        _multivariate,
        exact.full_covariance,
    ),
}


# --------------------------------------------------------------------------
# math: against the enumeration
# --------------------------------------------------------------------------


@pytest.mark.math
@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("prior_name", ["const", "geometric", "negative_binomial"])
@pytest.mark.parametrize("n", [2, 3, 6, 9])
def test_matches_enumeration_of_all_segmentations(model, prior_name, n):
    make_likelihood, make_data, reference = MODELS[model]
    data = make_data(n, seed=n)
    mass = _masses(n)[prior_name]
    rows = data.tolist()

    expected = brute_force_marginals(n, lambda a, b: reference(rows[a:b]), mass)
    log_marginals = offline_changepoint_marginals(
        data, _log_prior(mass), make_likelihood(), device="cpu"
    )

    assert log_marginals.shape == (n - 1,)
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), expected, rtol=1e-9, atol=1e-12
    )


@pytest.mark.math
@pytest.mark.parametrize("seed", range(5))
def test_matches_enumeration_on_random_series(seed, backend):
    # No planted change: the posterior is spread over many segmentations.
    n = 10
    gen = torch.Generator().manual_seed(100 + seed)
    data = torch.randn(n, generator=gen, dtype=torch.float64) * 2.0
    mass = _masses(n)["geometric"]
    rows = data.tolist()
    expected = brute_force_marginals(
        n, lambda a, b: exact.student_t(rows[a:b], 1.0, 1.0, 1.0, 0.0), mass
    )
    log_marginals = offline_changepoint_marginals(
        data,
        _log_prior(mass),
        off.StudentT(device="cpu"),
        device="cpu",
        backend=backend,
    )
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), expected, rtol=1e-9, atol=1e-12
    )


@pytest.mark.math
@pytest.mark.parametrize("offset", [1e4, 1e8, 1e10])
def test_matches_enumeration_far_from_zero(offset, backend):
    # Same check with the data at a large offset and the prior mean on it
    # (the case that lost tens of nats before the prefix sums were centered,
    # issue #55). The reference likelihoods are exact on the shifted data.
    n = 8
    data = _univariate(n, seed=11, offset=offset)
    mass = _masses(n)["const"]
    rows = data.tolist()
    expected = brute_force_marginals(
        n, lambda a, b: exact.student_t(rows[a:b], 1.0, 1.0, 1.0, offset), mass
    )
    log_marginals = offline_changepoint_marginals(
        data,
        _log_prior(mass),
        off.StudentT(device="cpu", mu0=offset),
        device="cpu",
        backend=backend,
    )
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), expected, rtol=1e-9, atol=1e-12
    )


@pytest.mark.math
def test_sum_is_the_expected_number_of_changepoints(backend):
    # E[number of changepoints | data] by enumeration, as a scalar check on
    # the whole vector.
    n = 9
    data = _univariate(n, seed=4)
    mass = _masses(n)["geometric"]
    rows = data.tolist()
    expected = brute_force_marginals(
        n, lambda a, b: exact.student_t(rows[a:b], 1.0, 1.0, 1.0, 0.0), mass
    ).sum()
    log_marginals = offline_changepoint_marginals(
        data,
        _log_prior(mass),
        off.StudentT(device="cpu"),
        device="cpu",
        backend=backend,
    )
    assert abs(log_marginals.exp().sum().item() - expected) < 1e-9


class _TableLikelihood(off.BaseLikelihood):
    """Segment log-likelihoods read from a table; only ``pdf``."""

    def __init__(self, table):
        super().__init__(device="cpu")
        self.table = table

    def pdf(self, data, t, s):
        return self.table[t, s]


@pytest.mark.math
@pytest.mark.parametrize("seed", range(8))
def test_matches_enumeration_with_impossible_segments(seed):
    # Some segments have likelihood 0, so some suffixes can have zero
    # evidence (Q[t] = -inf). The forward-backward pass must still match
    # the enumeration, without NaN. (The table's side of this is in
    # tests/test_offline_zero_evidence.py.)
    n = 7
    rng = np.random.default_rng(seed)
    table = {
        (a, b): (float("-inf") if rng.random() < 0.25 else float(-rng.random() * 3))
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    table[0, n] = -1.0  # the unsplit series is possible: nonzero evidence
    table[n - 2, n - 1] = table[n - 2, n] = float("-inf")
    table[n - 1, n] = float("-inf")  # Q[n-1] = -inf
    mass = _masses(n)["geometric"]
    expected = brute_force_marginals(n, lambda a, b: table[a, b], mass)
    log_marginals = offline_changepoint_marginals(
        torch.zeros(n, dtype=torch.float64), _log_prior(mass), _TableLikelihood(table)
    )
    assert not bool(torch.isnan(log_marginals).any())
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), expected, rtol=1e-9, atol=1e-12
    )


@pytest.mark.behavior
def test_zero_evidence_gives_no_changepoint_anywhere():
    n = 5
    table = {(a, b): float("-inf") for a in range(n) for b in range(a + 1, n + 1)}
    log_marginals = offline_changepoint_marginals(
        torch.zeros(n, dtype=torch.float64),
        partial(geometric_prior, p=0.3),
        _TableLikelihood(table),
    )
    assert bool(torch.isneginf(log_marginals).all())


@pytest.mark.behavior
def test_gradients_flow_and_match_the_table():
    # The detector is differentiable in the data; so is this function, and
    # the gradient of the same scalar is the same.
    n = 40
    prior = partial(const_prior, p=1 / (n + 1))
    data = _steps(n).requires_grad_(True)
    log_marginals = offline_changepoint_marginals(data, prior, off.StudentT())
    (from_marginals,) = torch.autograd.grad(log_marginals.exp().sum(), data)
    _, _, Pcp = offline_changepoint_detection(data, prior, off.StudentT())
    (from_table,) = torch.autograd.grad(torch.exp(Pcp).sum(), data)
    assert bool(torch.isfinite(from_marginals).all())
    assert from_marginals.abs().max() > 0
    assert torch.allclose(from_marginals, from_table, rtol=1e-7, atol=1e-10)
    plain = offline_changepoint_marginals(data.detach(), prior, off.StudentT())
    assert torch.allclose(log_marginals.detach(), plain, rtol=0.0, atol=1e-12)


# --------------------------------------------------------------------------
# behavior: relation to offline_changepoint_detection, contract, edge cases
# --------------------------------------------------------------------------


def _steps(n, seed=0):
    gen = torch.Generator().manual_seed(seed)
    level = (torch.arange(n) // 60 % 3).double() * 4.0
    return torch.randn(n, generator=gen, dtype=torch.float64) + level


def _library_priors(n):
    return {
        "const": partial(const_prior, p=1 / (n + 1)),
        "geometric": partial(geometric_prior, p=0.02),
        "negative_binomial": partial(negative_binomial_prior, k=2, p=0.05),
    }


@pytest.mark.behavior
@pytest.mark.parametrize("prior_name", ["const", "geometric", "negative_binomial"])
@pytest.mark.parametrize("n", [2, 3, 50, 300])
def test_equals_column_sums_of_the_changepoint_table(prior_name, n, backend):
    data = _steps(n)
    prior = _library_priors(n)[prior_name]
    _, _, Pcp = offline_changepoint_detection(
        data, prior, off.StudentT(device="cpu"), device="cpu", backend=backend
    )
    log_marginals = offline_changepoint_marginals(
        data, prior, off.StudentT(device="cpu"), device="cpu", backend=backend
    )
    from_table = torch.exp(Pcp).sum(0)
    assert log_marginals.shape == from_table.shape
    assert torch.allclose(log_marginals.exp(), from_table, rtol=1e-9, atol=1e-13)
    # In log space too (not only where the probability is visible).
    assert torch.allclose(
        log_marginals, torch.logsumexp(Pcp, dim=0), rtol=0.0, atol=1e-8
    )
    # Same detections at the usual threshold.
    assert torch.equal(log_marginals.exp() > 0.5, from_table > 0.5)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "make_likelihood, dims",
    [
        (lambda: off.MultivariateT(device="cpu"), 2),
        (lambda: off.IndependentFeaturesLikelihood(device="cpu"), 3),
        (lambda: off.FullCovarianceLikelihood(device="cpu"), 2),
        (lambda: off.StudentT(device="cpu"), 2),
    ],
    ids=["multivariate_t", "independent_features", "full_covariance", "student_t"],
)
def test_equals_column_sums_multivariate(make_likelihood, dims):
    n = 120
    gen = torch.Generator().manual_seed(5)
    data = torch.randn(n, dims, generator=gen, dtype=torch.float64)
    data[n // 2 :] *= 4.0
    data[n // 2 :, 0] += 3.0
    prior = partial(const_prior, p=1 / (n + 1))
    _, _, Pcp = offline_changepoint_detection(
        data, prior, make_likelihood(), device="cpu"
    )
    log_marginals = offline_changepoint_marginals(
        data, prior, make_likelihood(), device="cpu"
    )
    assert torch.allclose(
        log_marginals.exp(), torch.exp(Pcp).sum(0), rtol=1e-9, atol=1e-13
    )


@pytest.mark.behavior
@pytest.mark.parametrize("make_likelihood", [off.StudentT, off.MultivariateT])
def test_same_values_with_and_without_kept_rows(monkeypatch, make_likelihood):
    # Short series keep the segment likelihoods between the two passes; long
    # ones evaluate them twice. Same numbers, bit for bit.
    n = 90
    data = _steps(n).unsqueeze(1)
    prior = partial(geometric_prior, p=0.02)
    kept = offline_changepoint_marginals(data, prior, make_likelihood(device="cpu"))
    monkeypatch.setattr(bayesian_models, "_MARGINALS_CACHE_BYTES", 0)
    twice = offline_changepoint_marginals(data, prior, make_likelihood(device="cpu"))
    assert torch.equal(kept, twice)


@pytest.mark.math
@pytest.mark.parametrize("prior_name", ["const", "geometric", "negative_binomial"])
def test_matches_enumeration_without_kept_rows(monkeypatch, prior_name):
    # The O(T) memory path, against the enumeration directly.
    monkeypatch.setattr(bayesian_models, "_MARGINALS_CACHE_BYTES", 0)
    n = 9
    data = _univariate(n, seed=21)
    mass = _masses(n)[prior_name]
    rows = data.tolist()
    expected = brute_force_marginals(
        n, lambda a, b: exact.student_t(rows[a:b], 1.0, 1.0, 1.0, 0.0), mass
    )
    log_marginals = offline_changepoint_marginals(
        data, _log_prior(mass), off.StudentT(device="cpu"), device="cpu"
    )
    np.testing.assert_allclose(
        log_marginals.exp().numpy(), expected, rtol=1e-9, atol=1e-12
    )


@pytest.mark.behavior
def test_finds_planted_changes(backend):
    n = 240
    log_marginals = offline_changepoint_marginals(
        _steps(n),
        partial(const_prior, p=1 / (n + 1)),
        off.StudentT(device="cpu"),
        backend=backend,
    )
    probs = log_marginals.exp()
    assert bool((probs >= 0).all()) and bool((probs <= 1 + 1e-12).all())
    # Changes after indices 59, 119, 179: the mass sits within two points.
    for index in (59, 119, 179):
        assert probs[index - 2 : index + 3].sum() > 0.9
    assert 2.9 < probs.sum().item() < 3.5


@pytest.mark.behavior
def test_output_is_float64_on_the_cpu_and_leaves_inputs_alone(backend):
    data = _steps(80).float()  # float32 input
    before = data.clone()
    likelihood = off.StudentT(device="cpu")
    log_marginals = offline_changepoint_marginals(
        data, partial(const_prior, p=1 / 81), likelihood, backend=backend
    )
    assert log_marginals.dtype == torch.float64
    assert log_marginals.device.type == "cpu"
    assert log_marginals.shape == (79,)
    assert torch.equal(data, before)
    assert bool(torch.isfinite(log_marginals).all())


@pytest.mark.behavior
@pytest.mark.parametrize("kind", ["tensor64", "tensor32", "numpy", "list", "column"])
def test_input_types_agree(kind, backend):
    base = _steps(60)
    data = {
        "tensor64": base,
        "tensor32": base.float().double(),  # float32-representable values
        "numpy": base.float().double().numpy(),
        "list": base.float().double().tolist(),
        "column": base.float().double().unsqueeze(1),
    }[kind]
    reference = base if kind == "tensor64" else base.float().double()
    prior = partial(const_prior, p=1 / 61)
    expected = offline_changepoint_marginals(
        reference, prior, off.StudentT(), backend=backend
    )
    result = offline_changepoint_marginals(data, prior, off.StudentT(), backend=backend)
    assert torch.allclose(result, expected, rtol=0.0, atol=1e-10)


@pytest.mark.behavior
def test_single_observation_has_no_changepoint_position(backend):
    result = offline_changepoint_marginals(
        torch.tensor([1.5]),
        partial(const_prior, p=0.5),
        off.StudentT(device="cpu"),
        backend=backend,
    )
    assert result.shape == (0,)
    assert result.dtype == torch.float64


@pytest.mark.behavior
def test_two_observations_closed_form(backend):
    # One possible changepoint: p g(1) L(0) L(1) against (1 - g(1)) L(0, 1).
    data = torch.tensor([0.3, 2.1], dtype=torch.float64)
    likelihood = off.StudentT(device="cpu")
    split = likelihood.pdf(data, 0, 1) + likelihood.pdf(data, 1, 2) + math.log(0.2)
    whole = likelihood.pdf(data, 0, 2) + math.log(0.8)
    expected = split - math.log(math.exp(split) + math.exp(whole))
    result = offline_changepoint_marginals(
        data, lambda length: math.log(0.2), off.StudentT(device="cpu"), backend=backend
    )
    assert abs(result.item() - expected) < 1e-12


@pytest.mark.behavior
def test_constant_series(backend):
    n = 40
    prior = partial(const_prior, p=1 / (n + 1))
    data = torch.full((n,), 7.0, dtype=torch.float64)
    log_marginals = offline_changepoint_marginals(
        data, prior, off.StudentT(), backend=backend
    )
    _, _, Pcp = offline_changepoint_detection(
        data, prior, off.StudentT(), backend=backend
    )
    assert bool(torch.isfinite(log_marginals).all())
    assert torch.allclose(log_marginals.exp(), torch.exp(Pcp).sum(0), atol=1e-12)
    assert log_marginals.exp().max() < 0.5


@pytest.mark.behavior
def test_impossible_lengths_give_exact_zeros(backend):
    # A prior with no mass on lengths 1 and 2: no segment can end at index 0
    # or 1. The last segment may have any length, so nothing else is ruled
    # out.
    n = 12
    prior = partial(negative_binomial_prior, k=3, p=0.5)
    data = _steps(n)
    log_marginals = offline_changepoint_marginals(
        data, prior, off.StudentT(), backend=backend
    )
    _, _, Pcp = offline_changepoint_detection(
        data, prior, off.StudentT(), backend=backend
    )
    assert bool(torch.isneginf(log_marginals[:2]).all())
    assert bool(torch.isfinite(log_marginals[2:]).all())
    assert torch.allclose(log_marginals.exp(), torch.exp(Pcp).sum(0), atol=1e-12)
    assert not bool(torch.isnan(log_marginals).any())


@pytest.mark.behavior
def test_stays_finite_where_the_table_underflows(backend):
    # A prior that makes every changepoint cost exp(-800): the one huge
    # change is still certain, and a second changepoint away from it has
    # probability near exp(-800), below the smallest positive float64. The
    # table's column sums are 0 there; the log marginal is a finite number.
    n = 200
    gen = torch.Generator().manual_seed(2)
    data = torch.randn(n, generator=gen, dtype=torch.float64) * 0.01
    data[n // 2 :] += 1e6

    def prior(length):
        return -800.0

    log_marginals = offline_changepoint_marginals(
        data, prior, off.StudentT(), backend=backend
    )
    _, _, Pcp = offline_changepoint_detection(
        data, prior, off.StudentT(), backend=backend
    )
    from_table = torch.exp(Pcp).sum(0)
    assert bool(torch.isfinite(log_marginals).all())
    change = n // 2 - 1
    assert abs(log_marginals.exp()[change].item() - 1.0) < 1e-12
    assert abs(from_table[change].item() - 1.0) < 1e-12
    underflowed = from_table == 0  # all but the indices next to the change
    assert int(underflowed.sum()) > 150
    assert log_marginals[underflowed].max() < -745.0
    # In log space the table still has them, and they agree.
    assert torch.allclose(
        log_marginals, torch.logsumexp(Pcp, dim=0), rtol=0.0, atol=1e-8
    )


@pytest.mark.behavior
def test_rejects_what_the_detector_rejects(backend):
    data = _steps(20)
    with pytest.raises(ValueError, match="total mass"):
        offline_changepoint_marginals(
            data, partial(const_prior, p=0.5), off.StudentT(), backend=backend
        )
    with pytest.raises(ValueError, match="NaN or Inf"):
        offline_changepoint_marginals(
            torch.tensor([1.0, float("nan"), 2.0]),
            partial(const_prior, p=0.1),
            off.StudentT(),
            backend=backend,
        )
    with pytest.raises(ValueError, match="at least one observation"):
        offline_changepoint_marginals(
            torch.empty(0), partial(const_prior, p=0.1), off.StudentT(), backend=backend
        )


@pytest.mark.behavior
def test_rejects_data_of_another_dimension_than_the_likelihood():
    with pytest.raises(ValueError, match="2-dimensional observations"):
        offline_changepoint_marginals(
            torch.randn(10, 3), partial(const_prior, p=0.05), off.MultivariateT(dims=2)
        )


class _PdfOnly(off.BaseLikelihood):
    """A third-party likelihood: only ``pdf``, no vectorized rows."""

    def pdf(self, data, t, s):
        segment = torch.as_tensor(data, dtype=torch.float64)[t:s]
        return float(-0.5 * ((segment - segment.mean()) ** 2).sum() - 0.9 * (s - t))


class _CachedRows(_PdfOnly):
    """Hands out the same row tensors on every call, as a cache would."""

    def __init__(self):
        super().__init__(device="cpu")
        self.rows = {}

    def pdf_rows(self, data, t):
        if t not in self.rows:
            self.rows[t] = super().pdf_rows(data, t)
        return self.rows[t]


@pytest.mark.behavior
def test_likelihood_with_only_pdf():
    n = 30
    data = _steps(n)
    prior = partial(const_prior, p=1 / (n + 1))
    _, _, Pcp = offline_changepoint_detection(data, prior, _PdfOnly(device="cpu"))
    log_marginals = offline_changepoint_marginals(data, prior, _PdfOnly(device="cpu"))
    assert torch.allclose(log_marginals.exp(), torch.exp(Pcp).sum(0), atol=1e-12)


@pytest.mark.behavior
def test_rows_returned_by_the_likelihood_are_not_modified():
    n = 25
    data = _steps(n)
    prior = partial(const_prior, p=1 / (n + 1))
    likelihood = _CachedRows()
    first = offline_changepoint_marginals(data, prior, likelihood)
    snapshot = {t: row.clone() for t, row in likelihood.rows.items()}
    second = offline_changepoint_marginals(data, prior, likelihood)
    assert all(torch.equal(likelihood.rows[t], snapshot[t]) for t in snapshot)
    assert torch.equal(first, second)
    plain = offline_changepoint_marginals(data, prior, _PdfOnly(device="cpu"))
    assert torch.equal(first, plain)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "function", [offline_changepoint_marginals, offline_changepoint_detection]
)
def test_mps_request_falls_back_to_the_cpu_with_a_warning(monkeypatch, function):
    # MPS has no float64. Simulated here so the CPU-only CI covers the
    # fallback: the device resolves to "mps", the recursion must run on the
    # CPU and the warning must point at the caller.
    monkeypatch.setattr(
        bayesian_models, "get_device", lambda device=None: torch.device("mps")
    )
    likelihood = off.StudentT(device="cpu")
    data = torch.cat([torch.zeros(10), torch.ones(10)])
    with pytest.warns(UserWarning, match="MPS does not support float64") as record:
        result = function(data, partial(const_prior, p=1 / 21), likelihood)
    assert record[0].filename == __file__
    out = result if isinstance(result, torch.Tensor) else result[0]
    assert out.device.type == "cpu" and out.dtype == torch.float64
    assert likelihood.device.type == "cpu"


@pytest.mark.behavior
def test_no_warning_on_the_cpu():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        offline_changepoint_marginals(
            _steps(30), partial(const_prior, p=1 / 31), off.StudentT(device="cpu")
        )


@pytest.mark.gpu
@pytest.mark.behavior
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_matches_cpu():
    n = 150
    data = _steps(n)
    prior = partial(const_prior, p=1 / (n + 1))
    cpu = offline_changepoint_marginals(data, prior, off.StudentT(device="cpu"))
    gpu = offline_changepoint_marginals(data, prior, off.StudentT(device="cuda"))
    assert gpu.device.type == "cuda" and gpu.dtype == torch.float64
    assert torch.allclose(gpu.cpu(), cpu, rtol=0.0, atol=1e-9)


@pytest.mark.gpu
@pytest.mark.behavior
@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS not available",
)
def test_follows_an_mps_likelihood_back_to_the_cpu():
    likelihood = off.StudentT(device="mps")
    data = torch.cat([torch.zeros(10), torch.ones(10)])
    with pytest.warns(UserWarning, match="MPS does not support float64"):
        result = offline_changepoint_marginals(
            data, partial(const_prior, p=1 / 21), likelihood
        )
    assert result.device.type == "cpu"
    assert likelihood.device.type == "cpu"


def _benchmark_module(name):
    import importlib.util
    import os
    import sys

    folder = os.path.join(os.path.dirname(__file__), os.pardir, "benchmarks")
    path, modules = list(sys.path), set(sys.modules)
    sys.path.insert(0, folder)  # tcpd.py imports its siblings by bare name
    try:
        spec = importlib.util.spec_from_file_location(
            f"benchmark_{name}", os.path.join(folder, f"{name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        # tcpd.py also inserts its folder and imports ``metrics`` and
        # ``workloads`` as top-level modules; leave no trace of either.
        sys.path[:] = path
        for added in set(sys.modules) - modules:
            if getattr(sys.modules[added], "__file__", None) and os.path.dirname(
                os.path.abspath(sys.modules[added].__file__)
            ) == os.path.abspath(folder):
                del sys.modules[added]
    return module


@pytest.mark.behavior
@pytest.mark.parametrize("n_obs, dims", [(200, 1), (400, 1), (160, 2), (120, 5)])
def test_tcpd_benchmark_detections_are_the_same_by_both_readouts(n_obs, dims):
    # benchmarks/tcpd.py scores the offline detector twice, reading the
    # marginal probability from the changepoint table and from
    # offline_changepoint_marginals. On the benchmark's own synthetic series
    # (no download) the two readouts must report the same changepoints, at
    # the benchmark's threshold and at lower ones.
    tcpd = _benchmark_module("tcpd")
    workloads = _benchmark_module("workloads")
    data, _ = workloads.make_data(n_obs, dims=dims, seed=3)
    data = np.asarray(data, dtype=np.float64).reshape(n_obs, dims)
    data = (data - data.mean(axis=0)) / data.std(axis=0, ddof=1)  # as load_tcpd

    table, _ = tcpd.offline_probabilities(data, "table")
    marginals, _ = tcpd.offline_probabilities(data, "marginals")
    assert np.abs(table - marginals).max() < 1e-9
    for threshold in (0.5, 0.25, 0.05):
        assert workloads.offline_starts(table, threshold) == workloads.offline_starts(
            marginals, threshold
        )
    detected = tcpd.offline_cps(data, "marginals")
    assert detected == tcpd.offline_cps(data, "table")
    assert detected  # the comparison is not between two empty lists
    with pytest.raises(ValueError, match="unknown readout"):
        tcpd.offline_probabilities(data, "other")
