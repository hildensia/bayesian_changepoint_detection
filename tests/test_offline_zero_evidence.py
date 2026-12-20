"""
The offline changepoint table ``Pcp`` when a likelihood gives some segments
probability 0, so that a suffix ``data[t:]`` can have zero evidence
(``Q[t] = -inf``).

The ``math`` tests compare every entry of the table with a brute-force
posterior that shares no code with the library: each of the ``2**(n-1)``
segmentations is enumerated, its prior probability is written out from the
model definition (Fearnhead 2006, section 2) with mass functions typed in
here, its likelihood is the product of the tabulated segment likelihoods,
and ``exp(Pcp[j, t])`` is the share of the evidence held by the
segmentations whose ``j``-th changepoint (counting from 0) is at ``t``.
"""

import itertools
import math
from functools import partial

import numpy as np
import pytest
import torch

from bayesian_changepoint_detection import (
    offline_changepoint_detection,
    offline_changepoint_marginals,
)
from bayesian_changepoint_detection import offline_likelihoods as off
from bayesian_changepoint_detection.priors import const_prior

NEG_INF = float("-inf")


def brute_force_table(n, loglik, mass):
    """``table[j, t] = P(the j-th changepoint is at t | data)`` by enumeration.

    ``loglik[a, b]`` is the log marginal likelihood of ``data[a:b]`` as one
    segment, ``mass(l)`` the prior probability of a segment of length ``l``.
    Sums are taken in probability space with ``math.fsum``. Returns the
    table and the evidence.
    """
    shares = [[[] for _ in range(n - 1)] for _ in range(n - 1)]
    everything = []
    for cuts in itertools.product([False, True], repeat=n - 1):
        changepoints = [t for t in range(n - 1) if cuts[t]]
        ends = [t + 1 for t in changepoints] + [n]
        starts = [0] + ends[:-1]
        prior = 1.0
        for a, b in zip(starts[:-1], ends[:-1]):
            prior *= mass(b - a)
        prior *= 1.0 - math.fsum(mass(i) for i in range(1, n - starts[-1]))
        joint = prior * math.exp(math.fsum(loglik[a, b] for a, b in zip(starts, ends)))
        everything.append(joint)
        for j, t in enumerate(changepoints):
            shares[j][t].append(joint)
    evidence = math.fsum(everything)
    table = np.array([[math.fsum(cell) for cell in row] for row in shares])
    return table / evidence, evidence


MASSES = {
    "const": lambda n: lambda length: 1.0 / (n + 1),
    "geometric": lambda n: lambda length: 0.3 * 0.7 ** (length - 1),
    # negative binomial, k = 2, p = 0.4: C(l-1, 1) p^2 (1-p)^(l-2)
    "negative_binomial": lambda n: (
        lambda length: (
            (length - 1) * 0.4**2 * 0.6 ** (length - 2) if length >= 2 else 0.0
        )
    ),
}


def _log_prior(mass):
    def prior(length):
        value = mass(length)
        return math.log(value) if value > 0 else NEG_INF

    return prior


class _TableLikelihood(off.BaseLikelihood):
    """Segment log-likelihoods read from a table; only ``pdf``."""

    def __init__(self, table):
        super().__init__(device="cpu")
        self.table = table

    def pdf(self, data, t, s):
        return self.table[t, s]


def _random_table(n, seed, impossible=0.25):
    rng = np.random.default_rng(seed)
    table = {
        (a, b): (NEG_INF if rng.random() < impossible else float(-rng.random() * 3))
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    table[0, n] = -1.0  # the unsplit series is possible: nonzero evidence
    return table


def _detect(n, table, mass):
    return offline_changepoint_detection(
        torch.zeros(n, dtype=torch.float64),
        _log_prior(mass),
        _TableLikelihood(table),
        device="cpu",
    )


@pytest.mark.math
def test_reproduction_of_issue_125():
    # Only the segments that start at 3 are impossible, so Q[3] = -inf and
    # nothing else is. Versions up to 1.3.0 returned column sums
    # 0.0670, 0.0783, 0, 0.1036 for this input.
    n = 5
    table = {(a, b): -1.0 for a in range(n) for b in range(a + 1, n + 1)}
    table[3, 4] = table[3, 5] = NEG_INF
    expected, _ = brute_force_table(n, table, lambda length: 0.15)
    Q, _, Pcp = _detect(n, table, lambda length: 0.15)
    assert bool(torch.isneginf(Q[3])) and int(torch.isneginf(Q).sum()) == 1
    np.testing.assert_allclose(Pcp.exp().numpy(), expected, rtol=1e-12, atol=1e-15)
    # The four digits reported in the issue for the enumeration.
    np.testing.assert_allclose(
        Pcp.exp().sum(0).numpy(), [0.0670, 0.0826, 0.0, 0.1154], rtol=0, atol=5e-5
    )


def _enumerated_table(n, seed):
    """A random table whose last starts are impossible for some seeds."""
    table = _random_table(n, seed)
    if seed % 2:  # the last observation cannot stand alone: Q[n-1] = -inf
        table[n - 1, n] = NEG_INF
    if seed % 3 == 0:  # nor can anything start at n-2: Q[n-2] = -inf
        table[n - 2, n - 1] = table[n - 2, n] = NEG_INF
    return table


@pytest.mark.math
@pytest.mark.parametrize("prior_name", sorted(MASSES))
@pytest.mark.parametrize("seed", range(12))
def test_table_matches_enumeration_with_impossible_segments(prior_name, seed):
    n = 8
    table = _enumerated_table(n, seed)
    mass = MASSES[prior_name](n)
    expected, evidence = brute_force_table(n, table, mass)
    Q, _, Pcp = _detect(n, table, mass)
    assert not bool(torch.isnan(Pcp).any())
    assert math.isclose(math.exp(float(Q[0])), evidence, rel_tol=1e-12)
    np.testing.assert_allclose(Pcp.exp().numpy(), expected, rtol=1e-10, atol=1e-15)
    # An entry is exactly 0 where the enumeration finds no segmentation.
    np.testing.assert_array_equal(torch.isneginf(Pcp).numpy(), expected == 0)


@pytest.mark.behavior
@pytest.mark.parametrize("prior_name", sorted(MASSES))
def test_the_enumerated_tables_have_interior_suffixes_without_evidence(prior_name):
    # Guards the test above against passing because Q never was -inf where
    # it matters: on several of its tables an interior Q[t] is -inf and the
    # enumeration still puts mass on the rows after the first.
    n = 8
    mass = MASSES[prior_name](n)
    hit = 0
    for seed in range(12):
        table = _enumerated_table(n, seed)
        expected, _ = brute_force_table(n, table, mass)
        Q, _, _ = _detect(n, table, mass)
        hit += bool(torch.isneginf(Q[1 : n - 1]).any()) and bool(expected[1:].sum() > 0)
    assert hit >= 4


@pytest.mark.behavior
@pytest.mark.parametrize("prior_name", sorted(MASSES))
@pytest.mark.parametrize("seed", range(6))
def test_column_sums_equal_the_marginals_with_impossible_segments(prior_name, seed):
    # Two readouts of the same posterior by two code paths, each checked
    # against an enumeration elsewhere; here on a longer series than can be
    # enumerated.
    n = 40
    table = _random_table(n, seed, impossible=0.1)
    for start in (17, 31, n - 1):
        for end in range(start + 1, n + 1):
            table[start, end] = NEG_INF
    mass = MASSES[prior_name](n)
    Q, _, Pcp = _detect(n, table, mass)
    assert int(torch.isneginf(Q).sum()) >= 3
    log_marginals = offline_changepoint_marginals(
        torch.zeros(n, dtype=torch.float64),
        _log_prior(mass),
        _TableLikelihood(table),
        device="cpu",
    )
    np.testing.assert_allclose(
        Pcp.exp().sum(0).numpy(), log_marginals.exp().numpy(), rtol=1e-10, atol=1e-300
    )


@pytest.mark.behavior
def test_zero_evidence_for_all_the_data_gives_an_empty_table():
    n = 5
    table = {(a, b): NEG_INF for a in range(n) for b in range(a + 1, n + 1)}
    Q, _, Pcp = _detect(n, table, lambda length: 0.15)
    assert bool(torch.isneginf(Q[0]))
    assert bool(torch.isneginf(Pcp).all())


@pytest.mark.behavior
def test_gradients_are_finite_when_every_suffix_has_evidence():
    # The guard selects on Q; its unselected branch is a subtraction, whose
    # masked gradient is 0, so it adds no NaN to the gradient of the table.
    torch.manual_seed(0)
    data = torch.cat([torch.randn(8), torch.randn(8) + 4]).double().requires_grad_()
    n = len(data)
    Q, _, Pcp = offline_changepoint_detection(
        data, partial(const_prior, p=1 / (n + 1)), off.StudentT(device="cpu")
    )
    (gradient,) = torch.autograd.grad(Pcp.exp().sum(0)[7], data)
    assert bool(torch.isfinite(Q).all())
    assert bool(torch.isfinite(gradient).all()) and bool(gradient.abs().sum() > 0)
