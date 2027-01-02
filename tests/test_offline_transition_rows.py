"""
The rows of the offline changepoint table computed as products with the
transition matrix (``_TransitionRows``), which long series go through.

The ``math`` tests compare every entry of the table with an enumeration of
all segmentations (``brute_force_table``, which shares no code with the
library), with the constants of the product set so that a nine-point series
exercises everything a long one does: several blocks per row, entries left
out of a block, transition probabilities below the floor, and columns sent
back to the log-space sum. The ``behavior`` tests pin the product path to
the log-space path on series long enough to underflow float64.
"""

import math
from functools import partial

import numpy as np
import pytest
import torch

import bayesian_changepoint_detection.torch.bayesian_models as bayesian_models
from bayesian_changepoint_detection import offline_changepoint_detection
from bayesian_changepoint_detection import offline_likelihoods as off
from bayesian_changepoint_detection.priors import const_prior, geometric_prior
from tests.test_offline_zero_evidence import (
    MASSES,
    NEG_INF,
    _log_prior,
    _TableLikelihood,
    brute_force_table,
)

# (block, log range of a block, log floor of the transition matrix)
DEFAULT = (32, 100.0, -600.0)
SETTINGS = {
    "default": DEFAULT,
    "blocks_of_2": (2, 100.0, -600.0),
    "narrow_blocks": (3, 4.0, -600.0),
    "high_floor": (32, 100.0, -6.0),
    "everything": (2, 4.0, -6.0),
    "extreme": (4, 0.5, -1.0),
}


def _use_products(monkeypatch, block, log_range, floor):
    """Send every series through the products, with the given constants."""
    monkeypatch.setattr(bayesian_models, "_TRANSITION_ROWS_MIN_SIZE", 0)
    monkeypatch.setattr(bayesian_models, "_ROW_BLOCK", block)
    monkeypatch.setattr(bayesian_models, "_BLOCK_LOG_RANGE", log_range)
    monkeypatch.setattr(bayesian_models, "_TRANSITION_LOG_FLOOR", floor)


def _count_columns(monkeypatch):
    """Record how many columns each path settles: ``counts["log"]`` of ``counts["all"]``."""
    counts = {"all": 0, "log": 0}
    row = bayesian_models._TransitionRows.row
    log_space = bayesian_models._TransitionRows._log_space

    def counted_row(self, j, previous, head):
        counts["all"] += previous.numel()
        return row(self, j, previous, head)

    def counted_log_space(self, j, head, columns):
        counts["log"] += columns.numel()
        return log_space(self, j, head, columns)

    monkeypatch.setattr(bayesian_models._TransitionRows, "row", counted_row)
    monkeypatch.setattr(
        bayesian_models._TransitionRows, "_log_space", counted_log_space
    )
    return counts


def _wide_table(n, seed, impossible):
    """Segment log-likelihoods spread over tens of nats, some ``-inf``."""
    rng = np.random.default_rng(seed)
    table = {
        (a, b): (
            NEG_INF
            if rng.random() < impossible
            else float(-rng.random() * 12 * (b - a))
        )
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    if impossible:
        # Nothing can start at one interior index: that suffix has zero
        # evidence (Q = -inf there) and its row of the transition matrix is 0.
        start = 2 + seed % (n - 4)
        for end in range(start + 1, n + 1):
            table[start, end] = NEG_INF
    table[0, n] = -1.0  # nonzero evidence
    return table


def _detect(n, table, mass):
    return offline_changepoint_detection(
        torch.zeros(n, dtype=torch.float64),
        _log_prior(mass),
        _TableLikelihood(table),
        device="cpu",
    )


@pytest.mark.math
@pytest.mark.parametrize("setting", sorted(SETTINGS))
@pytest.mark.parametrize("prior_name", sorted(MASSES))
@pytest.mark.parametrize("impossible", [0.0, 0.25])
@pytest.mark.parametrize("seed", range(4))
def test_products_match_enumeration(monkeypatch, setting, prior_name, impossible, seed):
    _use_products(monkeypatch, *SETTINGS[setting])
    counts = _count_columns(monkeypatch)
    n = 9
    table = _wide_table(n, seed, impossible)
    mass = MASSES[prior_name](n)
    expected, _ = brute_force_table(n, table, mass)
    Q, _, Pcp = _detect(n, table, mass)
    assert counts["all"] > 0  # the products ran
    assert bool(torch.isneginf(Q[1 : n - 1]).any()) == bool(impossible)
    assert not bool(torch.isnan(Pcp).any())
    got = Pcp.exp().numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-300)
    np.testing.assert_array_equal(torch.isneginf(Pcp).numpy(), expected == 0)


@pytest.mark.math
def test_log_values_match_enumeration_far_below_float64(monkeypatch):
    # Likelihoods so spread out that much of the table is below exp(-745)
    # (and no row total is below exp(-1000), where the table stops):
    # the enumeration is done in log space here (math.fsum of exponentials
    # would underflow), one logaddexp per segmentation.
    _use_products(monkeypatch, *DEFAULT)
    counts = _count_columns(monkeypatch)
    n = 9
    rng = np.random.default_rng(0)
    table = {
        (a, b): float(-rng.random() * 300 * (b - a))
        for a in range(n)
        for b in range(a + 1, n + 1)
    }
    mass = MASSES["geometric"](n)
    expected = _log_space_enumeration(n, table, mass)
    _, _, Pcp = _detect(n, table, mass)
    got = Pcp.numpy()
    assert (expected < -745).sum() > 10  # 0 in probability space, finite here
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(expected))
    finite = np.isfinite(expected)
    np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-12, atol=1e-9)
    assert counts["log"] > 0  # some columns needed the log-space sum


@pytest.mark.behavior
def test_kept_products_cannot_underflow():
    # A kept block entry is at least exp(-_BLOCK_LOG_RANGE) of its block's
    # largest, a kept transition probability at least
    # exp(_TRANSITION_LOG_FLOOR); their product must stay a normal float64
    # (above exp(-708.4)), or it could vanish without being counted in the
    # bound on what was left out.
    floor = bayesian_models._BLOCK_LOG_RANGE - bayesian_models._TRANSITION_LOG_FLOOR
    assert floor < 708
    assert math.exp(-floor) >= np.finfo(np.float64).tiny


# Found by the review of #128: with a block log range of 140 (so kept
# products can reach exp(-740) and underflow uncounted), entry [4, 5] of
# this table was off by 7.6e-8 in log space. With the real constants it is
# exact.
_UNDERFLOW_TABLE = {
    (0, 1): -400, (0, 2): -599.5, (0, 3): -1, (0, 4): 0, (0, 5): -400,
    (0, 6): NEG_INF, (0, 7): NEG_INF, (0, 8): 0, (1, 2): -400, (1, 3): -599.5,
    (1, 4): -50, (1, 5): -300, (1, 6): NEG_INF, (1, 7): -300, (1, 8): -150,
    (2, 3): -598, (2, 4): -50, (2, 5): -300, (2, 6): -400, (2, 7): -120,
    (2, 8): -150, (3, 4): -120, (3, 5): NEG_INF, (3, 6): -1, (3, 7): -1,
    (3, 8): -120, (4, 5): 0, (4, 6): -599.5, (4, 7): NEG_INF, (4, 8): -599.5,
    (5, 6): -598, (5, 7): -1, (5, 8): -300, (6, 7): -300, (6, 8): -300,
    (7, 8): -400,
}  # fmt: skip


def _log_space_enumeration(n, table, mass):
    """``log P(the j-th changepoint is at t | data)``, enumerated in log space."""
    cells = np.full((n - 1, n - 1), NEG_INF)
    evidence = NEG_INF
    for bits in range(2 ** (n - 1)):
        changepoints = [t for t in range(n - 1) if bits >> t & 1]
        ends = [t + 1 for t in changepoints] + [n]
        starts = [0] + ends[:-1]
        last = 1.0 - math.fsum(mass(i) for i in range(1, n - starts[-1]))
        log_joint = math.log(last) if last > 0 else NEG_INF
        for a, b in zip(starts, ends):
            log_joint += table[a, b]
        for a, b in zip(starts[:-1], ends[:-1]):
            log_joint += math.log(mass(b - a)) if mass(b - a) > 0 else NEG_INF
        evidence = np.logaddexp(evidence, log_joint)
        for j, t in enumerate(changepoints):
            cells[j, t] = np.logaddexp(cells[j, t], log_joint)
    return cells - evidence


@pytest.mark.math
@pytest.mark.parametrize("log_range", [100.0, 140.0])
def test_underflow_regression_table(monkeypatch, log_range):
    # The real constants give the enumeration; a block log range that
    # breaks the rule above does not (the test can fail).
    _use_products(monkeypatch, DEFAULT[0], log_range, DEFAULT[2])
    n = 8
    mass = MASSES["geometric"](n)
    expected = _log_space_enumeration(n, _UNDERFLOW_TABLE, mass)
    _, _, Pcp = _detect(n, _UNDERFLOW_TABLE, mass)
    got = Pcp.numpy()
    # The table stops after the first row whose total is below exp(-1000).
    totals = np.logaddexp.reduce(expected, axis=1)
    computed = np.concatenate([[True], totals[:-1] >= -1000])
    assert not computed.all() and np.isneginf(got[~computed]).all()
    got, expected = got[computed], expected[computed]
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    error = float(np.abs(got[finite] - expected[finite]).max())
    if log_range == 100.0:
        assert error < 1e-10
    else:
        assert error > 1e-8


@pytest.mark.behavior
def test_both_paths_are_exercised_by_the_small_constants(monkeypatch):
    # Guards the enumeration test: with the default constants a nine-point
    # table is settled by the products alone, with the small ones part of
    # it goes back to the log-space sum and part does not.
    n = 9
    mass = MASSES["geometric"](n)
    fractions = {}
    for setting, constants in SETTINGS.items():
        with monkeypatch.context() as patch:
            _use_products(patch, *constants)
            counts = _count_columns(patch)
            for seed in range(4):
                _detect(n, _wide_table(n, seed, 0.25), mass)
            fractions[setting] = counts["log"] / counts["all"]
    assert fractions["default"] == 0 and fractions["blocks_of_2"] == 0
    for setting in ("narrow_blocks", "high_floor", "everything", "extreme"):
        assert 0 < fractions[setting] < 1, (setting, fractions)


@pytest.mark.behavior
def test_the_enumeration_catches_a_product_accepted_without_the_bound(monkeypatch):
    # With the acceptance test switched off (every product kept, whatever
    # was left out) the table is wrong: the tests above have teeth.
    _use_products(monkeypatch, *SETTINGS["everything"])
    monkeypatch.setattr(bayesian_models, "_LEFT_OUT_MARGIN", NEG_INF)
    n = 9
    mass = MASSES["geometric"](n)
    worst = 0.0
    for seed in range(4):
        table = _wide_table(n, seed, 0.0)
        expected, _ = brute_force_table(n, table, mass)
        _, _, Pcp = _detect(n, table, mass)
        positive = expected > 0
        relative = np.abs(Pcp.exp().numpy() - expected)[positive] / expected[positive]
        worst = max(worst, float(relative.max()))
    assert worst > 1e-3


def _jumps(n, seed):
    """Level shifts large enough that segments across them fall below exp(-600)."""
    generator = torch.Generator().manual_seed(seed)
    level = (torch.arange(n) // 90 % 4).double() * 300.0
    return level + torch.randn(n, generator=generator, dtype=torch.float64)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "prior",
    [
        pytest.param(lambda n: partial(const_prior, p=1.0 / (n + 1)), id="const"),
        pytest.param(lambda n: partial(geometric_prior, p=0.02), id="geometric"),
    ],
)
def test_products_equal_the_log_space_table_on_a_long_series(monkeypatch, prior):
    n = 450
    assert n >= bayesian_models._TRANSITION_ROWS_MIN_SIZE
    data = _jumps(n, seed=1)
    counts = _count_columns(monkeypatch)
    _, _, fast = offline_changepoint_detection(
        data, prior(n), off.StudentT(device="cpu"), device="cpu"
    )
    assert 0 < counts["log"] < counts["all"]  # both paths were needed
    with monkeypatch.context() as patch:
        patch.setattr(bayesian_models, "_TRANSITION_ROWS_MIN_SIZE", n + 1)
        _, _, reference = offline_changepoint_detection(
            data, prior(n), off.StudentT(device="cpu"), device="cpu"
        )
    fast, reference = fast.numpy(), reference.numpy()
    # Nothing is lost to underflow: the same entries are finite, including
    # those below the smallest positive float64.
    np.testing.assert_array_equal(np.isfinite(fast), np.isfinite(reference))
    finite = np.isfinite(reference)
    assert (reference[finite] < -745).sum() > 1000
    np.testing.assert_allclose(fast[finite], reference[finite], rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        np.exp(fast).sum(0), np.exp(reference).sum(0), rtol=0, atol=1e-11
    )


@pytest.mark.behavior
def test_short_series_keep_the_log_space_loop(monkeypatch):
    counts = _count_columns(monkeypatch)
    n = bayesian_models._TRANSITION_ROWS_MIN_SIZE - 1
    offline_changepoint_detection(
        _jumps(n, seed=0),
        partial(const_prior, p=1.0 / (n + 1)),
        off.StudentT(device="cpu"),
        device="cpu",
    )
    assert counts["all"] == 0


@pytest.mark.behavior
def test_autograd_and_legacy_truncation_keep_the_log_space_loop(monkeypatch):
    monkeypatch.setattr(bayesian_models, "_TRANSITION_ROWS_MIN_SIZE", 0)
    counts = _count_columns(monkeypatch)
    n = 40
    data = _jumps(n, seed=0)
    prior = partial(const_prior, p=1.0 / (n + 1))
    _, _, plain = offline_changepoint_detection(data, prior, off.StudentT(device="cpu"))
    products = counts["all"]
    assert products > 0
    _, _, tracked = offline_changepoint_detection(
        data.clone().requires_grad_(), prior, off.StudentT(device="cpu")
    )
    with pytest.warns(DeprecationWarning):
        offline_changepoint_detection(
            data, prior, off.StudentT(device="cpu"), truncate=-20.0
        )
    assert counts["all"] == products
    (gradient,) = torch.autograd.grad(tracked.exp().sum(), tracked, allow_unused=True)
    assert tracked.requires_grad and gradient is not None
    finite = torch.isfinite(plain)
    assert bool((torch.isfinite(tracked) == finite).all())
    np.testing.assert_allclose(
        tracked.detach()[finite].numpy(), plain[finite].numpy(), rtol=1e-12, atol=1e-9
    )
