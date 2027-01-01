"""
Tests for ``negative_binomial_hazard``.

``math``: the hazard equals ``pmf(r + 1) / P(length >= r + 1)`` computed
with ``scipy.stats.nbinom`` (length - k is scipy's number of failures).
``behavior``: agreement with the conditional probability implied by
``negative_binomial_prior``, the k = 1 reduction, shapes, devices, input checks, and use
with the online detector.
"""

from functools import partial

import numpy as np
import pytest
import torch
from scipy.stats import nbinom

from bayesian_changepoint_detection import (
    StudentT,
    changepoint_probabilities,
    constant_hazard,
    negative_binomial_hazard,
    negative_binomial_prior,
    online_changepoint_detection,
)


def scipy_hazard(k, p, r):
    """H(r) = P(L = r + 1) / P(L >= r + 1) with L - k ~ nbinom(k, p)."""
    if r + 1 < k:
        return 0.0
    survival = nbinom.sf(r - k, k, p)  # P(L - k > r - k) = P(L >= r + 1)
    return nbinom.pmf(r + 1 - k, k, p) / survival if survival > 0 else 1.0


@pytest.mark.math
@pytest.mark.parametrize("k, p", [(1, 0.1), (3, 0.05), (5, 0.3), (2, 1.0), (10, 0.02)])
def test_matches_scipy(k, p):
    r = torch.arange(300)
    hazard = negative_binomial_hazard(k, p, r, device="cpu").double().numpy()
    expected = np.array([scipy_hazard(k, p, int(v)) for v in r])
    np.testing.assert_allclose(hazard, expected, rtol=1e-6, atol=1e-9)


@pytest.mark.math
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_p_one_is_a_point_mass_at_k(k):
    # With p = 1 every segment has length k. A run of r < k - 1 observations
    # cannot end with the next one, so H(r) = 0, and a run of k - 1 must, so
    # H(k - 1) = 1. A longer run has probability 0, and its hazard is 0 / 0:
    # the function returns 1 there. Up to 1.3.1 a call whose table of
    # segment lengths stopped before k returned 1 at every run length.
    for r in range(2 * k + 2):
        expected = scipy_hazard(k, 1.0, r)
        assert expected == (0.0 if r < k - 1 else 1.0)
        one = negative_binomial_hazard(k, 1.0, torch.tensor([r]), device="cpu")
        assert one.item() == expected
        upto = negative_binomial_hazard(k, 1.0, r + 1, device="cpu")
        assert upto[r].item() == expected


@pytest.mark.math
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("p", [0.02, 0.3, 0.9, 0.999, 1.0])
def test_a_call_on_one_run_length_matches_scipy(k, p):
    # Run lengths up to 90: at p = 0.999 the survival function of scipy
    # underflows to 0 near 100, where the hazard is still 0.999.
    for r in [0, 1, 2, 3, 4, 7, 8, 15, 16, 40, 90]:
        one = negative_binomial_hazard(k, p, torch.tensor([r]), device="cpu")
        assert one.item() == pytest.approx(scipy_hazard(k, p, r), rel=1e-6, abs=1e-9)


@pytest.mark.math
@pytest.mark.parametrize("k, p", [(20, 0.02), (50, 0.05), (100, 0.05), (100, 0.01)])
def test_a_shape_whose_mode_is_far_out_matches_scipy(k, p):
    # The pmf rises up to length (k - 1) / p. Up to 1.3.1 the sum of the
    # survival function could stop below it: at k = 100 and p = 0.05 a call
    # on run length 1023 alone returned 4.1e-11 where the hazard is 1.6e-11.
    # scipy takes the survival function from the incomplete beta function.
    mode = int((k - 1) / p)
    for r in [k - 1, k, mode // 4, mode // 2, mode, 2 * mode, 4 * mode]:
        one = negative_binomial_hazard(k, p, torch.tensor([r]), device="cpu")
        assert one.item() == pytest.approx(scipy_hazard(k, p, r), rel=1e-6, abs=1e-40)


@pytest.mark.behavior
@pytest.mark.parametrize("k, p", [(20, 0.02), (50, 0.05), (100, 0.05), (100, 0.01)])
def test_one_hazard_per_run_length_with_a_mode_far_out(k, p):
    whole = negative_binomial_hazard(k, p, 1 << 16, device="cpu")
    for r in [0, k - 2, k - 1, k, 127, 1023, 4095, 8191, 40000, (1 << 16) - 1]:
        one = negative_binomial_hazard(k, p, torch.tensor([r]), device="cpu")
        assert one.item() == whole[r].item()
        upto = negative_binomial_hazard(k, p, r + 1, device="cpu")
        assert upto[r].item() == whole[r].item()


@pytest.mark.behavior
@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("p", [0.02, 0.3, 0.9, 0.999, 1.0])
def test_a_run_length_has_one_hazard_whatever_else_is_in_the_call(k, p):
    # The hazard is a function of the run length alone. The detectors call
    # it on a growing range of run lengths, and the Rust backend calls it
    # once on all of them.
    whole = negative_binomial_hazard(k, p, 200, device="cpu")
    for r in range(200):
        one = negative_binomial_hazard(k, p, torch.tensor([r]), device="cpu")
        assert one.item() == whole[r].item()
        upto = negative_binomial_hazard(k, p, r + 1, device="cpu")
        assert upto[r].item() == whole[r].item()


@pytest.mark.behavior
def test_is_the_conditional_probability_of_the_offline_prior():
    # Same closed-form pmf through a second code path (the offline prior),
    # so behavior, not math; test_matches_scipy is the independent check.
    # H(r) = g(r + 1) / (1 - sum_{l <= r} g(l)) with g the offline prior.
    k, p = 4, 0.1
    lengths = torch.arange(1, 400)
    g = np.exp(
        negative_binomial_prior(lengths, k=k, p=p, device="cpu").double().numpy()
    )
    survival = 1.0 - np.concatenate([[0.0], np.cumsum(g)])  # P(L >= l), l = 1..
    r = np.arange(60)
    expected = g[r] / survival[r]
    hazard = negative_binomial_hazard(k, p, torch.as_tensor(r), device="cpu")
    np.testing.assert_allclose(hazard.double().numpy(), expected, rtol=1e-5, atol=1e-9)


@pytest.mark.behavior
def test_k_one_is_the_constant_hazard():
    r = torch.arange(50)
    assert torch.allclose(
        negative_binomial_hazard(1, 0.04, r, device="cpu"),
        constant_hazard(25.0, r, device="cpu"),
    )


@pytest.mark.behavior
def test_shapes_dtype_and_device():
    assert negative_binomial_hazard(2, 0.5, 7, device="cpu").shape == (7,)
    r = torch.arange(12).reshape(3, 4)
    hazard = negative_binomial_hazard(2, 0.5, r)
    assert hazard.shape == (3, 4)
    assert hazard.dtype == torch.float32
    assert hazard.device == r.device
    assert negative_binomial_hazard(2, 0.5, torch.arange(0)).numel() == 0


@pytest.mark.behavior
def test_long_runs_approach_p():
    hazard = negative_binomial_hazard(3, 0.01, torch.tensor([20000]), device="cpu")
    assert hazard.item() == pytest.approx(0.01, rel=0.02)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "k, p", [(0, 0.5), (-1, 0.5), (1.5, 0.5), (True, 0.5), (1, 0.0), (1, 1.5)]
)
def test_invalid_parameters(k, p):
    with pytest.raises(ValueError):
        negative_binomial_hazard(k, p, 5, device="cpu")


@pytest.mark.behavior
def test_negative_run_lengths_are_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        negative_binomial_hazard(2, 0.5, torch.tensor([1, -1]), device="cpu")


@pytest.mark.behavior
def test_drives_the_online_detector():
    # Rate over 20 draws (mean shift 0 -> 3 at 80, unit noise): at least 0.9
    # of the lag-10 probability within +-3 of the change and no other
    # position above 0.5. Measured when written: 19/20, the same draws as
    # constant_hazard(150) (the miss holds 0.79 in the window).
    hits = 0
    for seed in range(20):
        gen = torch.Generator().manual_seed(seed)
        data = torch.cat(
            [torch.randn(80, generator=gen), torch.randn(80, generator=gen) + 3]
        )
        R, _ = online_changepoint_detection(
            data,
            partial(negative_binomial_hazard, 3, 0.02, device="cpu"),  # mean 150
            StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0, device="cpu"),
            device="cpu",
        )
        probs = changepoint_probabilities(R, lag=10).clone()
        probs[0] = 0.0  # the prior, not a detection
        window = probs[77:84]
        outside = torch.cat([probs[:77], probs[84:]])
        hits += bool(window.sum() >= 0.9) and bool(outside.max() < 0.5)
    assert hits >= 18
