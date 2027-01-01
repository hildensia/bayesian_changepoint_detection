"""
Core Bayesian changepoint detection algorithms.

This module implements both online and offline Bayesian changepoint detection
algorithms using PyTorch for efficient computation and GPU acceleration.
"""

import math
import warnings
from typing import Callable, Optional, Union

import torch

from . import _rust_backend
from ._rust_backend import (
    check_backend,
    parse_model,
    parse_offline_model,
    parse_online_likelihood,
    rust_call,
)
from .device import ensure_tensor, get_device
from .offline_likelihoods import BaseLikelihood as OfflineLikelihood
from .online_likelihoods import BaseLikelihood as OnlineLikelihood

# Log probabilities below this are 0 in float64 (exp underflows below -745);
# the offline changepoint table stops at the first row whose mass is lower.
_NEGLIGIBLE_LOG_MASS = -1000.0

# Rows of the offline changepoint table in probability space
# (_TransitionRows). A row of Pcp is split into blocks of _ROW_BLOCK entries,
# each scaled by its largest; entries more than exp(_BLOCK_LOG_RANGE) below
# that, and transition probabilities below exp(_TRANSITION_LOG_FLOOR), are
# left out of the product. _BLOCK_LOG_RANGE - _TRANSITION_LOG_FLOOR must stay
# below 708 (tests/test_offline_transition_rows.py checks it): every product
# that is kept is then at least exp(-700), a normal float64 (the smallest is
# exp(-708.4)), so none underflows outside the bound on what was left out.
# A result is kept only if it exceeds that bound by exp(_LEFT_OUT_MARGIN),
# about 1 / eps.
# Below _TRANSITION_ROWS_MIN_SIZE observations the per-row overhead outweighs
# the gain and the table is filled in log space as before.
_TRANSITION_ROWS_MIN_SIZE = 400
_ROW_BLOCK = 32
_BLOCK_LOG_RANGE = 100.0
_TRANSITION_LOG_FLOOR = -600.0
_LEFT_OUT_MARGIN = 37.0

# offline_changepoint_marginals keeps the segment likelihoods between its two
# passes while they fit in this many bytes (4 T^2: up to T = 8192, where the
# measured peak, temporaries included, is about 310 MB), and
# evaluates them twice beyond.
_MARGINALS_CACHE_BYTES = 2**28


def _log_run_length_update(
    log_posterior: torch.Tensor,
    pred_log_probs: torch.Tensor,
    H: torch.Tensor,
    index: int,
    keep: Optional[int] = None,
) -> torch.Tensor:
    """
    One observation of the run-length recursion, on logarithms.

    Adams & MacKay (2007), algorithm 1, steps 4 to 7. With ``P(r)`` the
    posterior before the observation ``x``:
    growth ``P'(r + 1) = P(r) p(x | r) (1 - H(r))``, changepoint
    ``P'(0) = sum_r P(r) p(x | r) H(r)``, then ``P'`` is divided by its sum.
    A product is a sum of logarithms and each sum is a log-sum-exp, so
    a density below the float32 range of probabilities (about ``exp(-103)``)
    keeps its run length in the recursion.

    Parameters
    ----------
    log_posterior : torch.Tensor
        ``log P(r)`` for run lengths ``0 .. n - 1``.
    pred_log_probs : torch.Tensor
        ``log p(x | r)`` for the same run lengths.
    H : torch.Tensor
        Hazard probabilities for the same run lengths.
    index : int
        Number of observations before ``x``, for the error message.
    keep : int or None
        If given, only run lengths ``0 .. keep - 1`` are kept and normalized.

    Returns
    -------
    torch.Tensor
        ``log P'(r)`` for run lengths ``0 .. n``, or ``0 .. keep - 1``.

    Raises
    ------
    ValueError
        If the sum of the kept ``P'`` is zero, infinite or NaN. The range
        of ``H`` is not checked: a value outside ``[0, 1]`` raises only
        where it makes a kept entry NaN.
    """
    # A log density of -5000 is a float32 with steps of 5e-4, which adding
    # log P(r) to it would round to. Only differences of log densities
    # matter, and the differences to the largest are small numbers. The
    # state keeps its dtype if a likelihood returns another one.
    relative = pred_log_probs - pred_log_probs.max()
    joint = log_posterior + relative.to(log_posterior.dtype)
    # Each sum is taken on its terms divided by the largest, which is
    # logsumexp written out: on vectors this short, torch.logsumexp costs
    # more than the rest of the step. The hazard is inside the terms, so
    # the largest is one that the hazard keeps. Where the hazard is zero for
    # every run length, the clamp makes the sum -inf and not NaN.
    terms = joint + torch.log(H)
    peak = terms.max().clamp(min=torch.finfo(terms.dtype).min)
    changepoint = peak + torch.log(torch.exp(terms - peak).sum())
    new = torch.cat([changepoint.reshape(1), joint + torch.log1p(-H)])
    if keep is not None:
        new = new[:keep]
    peak = new.max()
    total = (peak + torch.log(torch.exp(new - peak).sum())).item()
    if not math.isfinite(total):
        raise ValueError(
            "no run length has a finite, positive probability after "
            f"observation {index}: its predictive density is zero or not "
            "finite under every run length that is kept, or the hazard is "
            "not a probability"
        )
    return new - total


def _nan_to_neg_inf(x: torch.Tensor) -> torch.Tensor:
    """Map NaN to -inf while leaving +/-inf untouched.

    ``torch.nan_to_num`` with default ``posinf``/``neginf`` would also clamp
    infinities to finite extrema, turning impossible (log-probability -inf)
    entries into finite values that then take part in later recursions.
    """
    return torch.where(torch.isnan(x), torch.full_like(x, float("-inf")), x)


class _TransitionRows:
    """Rows of the offline changepoint table by transition-matrix products.

    With ``W[a, t] = P[a, t] g(t - a + 1) Q[t + 1] / Q[a]``, the probability
    that the segment starting at ``a`` ends at ``t`` (Fearnhead 2006,
    section 2.1: the distribution of a changepoint given the previous one),
    row ``j`` of the table is row ``j - 1`` times ``W``:

        exp(Pcp[j, t]) = sum_a exp(Pcp[j - 1, a - 1]) W[a, t]

    ``W`` does not depend on ``j``, so it is exponentiated once and each row
    costs one product instead of one ``logsumexp`` over a ``[T, T]`` block.

    A table row spans far more than the range of float64 (entries of
    ``exp(-2000)`` next to entries near 1), and all of it is returned in log
    space, so the product is not taken at one scale. The previous row is cut
    into blocks of ``_ROW_BLOCK`` consecutive entries, each block is divided
    by its largest entry, multiplied by its rows of ``W``, and the partial
    sums are added in log space. Two kinds of terms are left out: entries
    more than ``exp(_BLOCK_LOG_RANGE)`` below the largest of their block, and
    entries of ``W`` below ``exp(_TRANSITION_LOG_FLOOR)``. For every column
    the mass left out is bounded from above,

        left out(t) <= sum of the row entries left out                (W <= 1)
                     + exp(_TRANSITION_LOG_FLOOR) sum_{a <= reach(t)} exp(Pcp[j-1, a-1])

    where ``reach(t)`` is the last ``a`` whose ``W[a, t]`` is below the
    floor. A column whose product exceeds the bound by
    ``exp(_LEFT_OUT_MARGIN)`` is exact to rounding: what was left out is
    below one unit in its last place. Every other column is evaluated with
    the log-space sum over ``B`` that the table used up to 1.3.0, so no
    entry is lost to underflow, however small.

    ``W <= 1`` holds by construction when ``Q`` is the full sum of eq. 2
    (every term of that sum is at most the sum); it does not hold under the
    legacy ``truncate`` rule, which this class is not used for.
    """

    def __init__(self, B: torch.Tensor, Q: torch.Tensor):
        # B[a - 1, t - 1] = log(P[a, t] g(t - a + 1) Q[t + 1]) for a, t in 1 .. n - 2.
        size = B.shape[0]
        block_count = -(-size // _ROW_BLOCK)
        neg_inf = float("-inf")
        suffix = Q[1 : size + 1].unsqueeze(1)
        W = torch.full(
            (block_count * _ROW_BLOCK, size), neg_inf, device=B.device, dtype=B.dtype
        )
        # A start with zero evidence (Q[a] = -inf) is never reached: its row
        # of W is 0, where the subtraction would give NaN.
        W[:size] = torch.where(torch.isneginf(suffix), suffix, B - suffix)
        below = (W[:size] < _TRANSITION_LOG_FLOOR) & ~torch.isneginf(W[:size])
        # reach[t]: how many leading rows can hold an entry of column t that
        # is below the floor (0 if the column has none).
        from_bottom = below.flip(0).to(torch.uint8).argmax(dim=0)
        self.reach = torch.where(
            below.any(dim=0), size - from_bottom, torch.zeros_like(from_bottom)
        )
        del below, from_bottom
        # Zeroing what is below the floor keeps every kept product at least
        # exp(-700); the bound on what was left out covers these entries
        # either way.
        W.masked_fill_(W < _TRANSITION_LOG_FLOOR, neg_inf).exp_()
        self.W = W.view(block_count, _ROW_BLOCK, size)
        self.B = B
        self.size = size
        self.padded = torch.full(
            (block_count * _ROW_BLOCK,), neg_inf, device=B.device, dtype=B.dtype
        )

    def row(self, j: int, previous: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
        """``Pcp[j, j:]`` from ``previous = Pcp[j - 1, j - 1 : n - 2]``.

        ``head`` is ``previous - Q[j : n - 1]``, the factor of the log-space
        sum, used for the columns the product cannot settle.
        """
        neg_inf = float("-inf")
        first = (j - 1) // _ROW_BLOCK
        self.padded[: j - 1] = neg_inf
        self.padded[j - 1 : self.size] = previous
        blocks = self.padded.view(-1, _ROW_BLOCK)[first:]
        top = blocks.max(dim=1, keepdim=True).values
        top = torch.where(torch.isneginf(top), torch.zeros_like(top), top)
        scaled = blocks - top
        out_of_range = scaled < -_BLOCK_LOG_RANGE
        weights = scaled.masked_fill(out_of_range, neg_inf).exp()
        sums = torch.bmm(weights.unsqueeze(1), self.W[first:]).squeeze(1)
        row = torch.logsumexp(sums.log() + top, dim=0)[j - 1 :]

        # Upper bound on the mass left out of each column (log space).
        running = torch.logcumsumexp(previous, dim=0)
        running = torch.cat([running.new_full((1,), neg_inf), running])
        reach = (self.reach[j - 1 :] - (j - 1)).clamp(min=0)
        left_out = _TRANSITION_LOG_FLOOR + running[reach]
        dropped = out_of_range & ~torch.isneginf(scaled)
        if bool(dropped.any()):
            left_out = torch.logaddexp(
                left_out, torch.logsumexp(blocks[dropped], dim=0)
            )
        settled = (row >= left_out + _LEFT_OUT_MARGIN) | torch.isneginf(left_out)
        redo = torch.nonzero(~settled).squeeze(1)
        if redo.numel():
            row[redo] = self._log_space(j, head, redo)
        return row

    def _log_space(self, j: int, head: torch.Tensor, columns: torch.Tensor):
        """The given columns of row ``j`` by the log-space sum over ``B``."""
        M = self.B[j - 1 :, j - 1 :][:, columns] + head.unsqueeze(1)
        return torch.logsumexp(M, dim=0)


def _validate_data(data: torch.Tensor, likelihood_model) -> torch.Tensor:
    """Check ``data`` against the input contract shared by all detectors.

    ``data`` must be ``[T]`` (univariate) or ``[T, D]`` (one row per
    observation), non-empty, real and finite. When the likelihood declares
    its dimension (``likelihood_model.dims``), each observation must have
    that many components; a ``[D, T]`` tensor is reported as transposed.
    Raises ``ValueError`` instead of letting a bad input fail deep inside a
    likelihood, or worse, run and return a result for the wrong model.

    Returns ``data``, reshaped to ``[T, 1]`` when it is ``[T]`` and the
    likelihood declares ``dims == 1``: such a likelihood takes a length-1
    vector per observation, not a scalar.
    """
    shape = tuple(data.shape)
    if data.dim() not in (1, 2):
        raise ValueError(f"data must have shape [T] or [T, D], got {list(shape)}")
    if shape[0] == 0:
        raise ValueError("data must contain at least one observation")
    if data.is_complex():
        raise ValueError(f"data must be real, got dtype {data.dtype}")
    if not bool(torch.isfinite(data).all()):
        raise ValueError("data contains NaN or Inf; remove or impute them first")
    dims = getattr(likelihood_model, "dims", None)
    if isinstance(dims, int) and not isinstance(dims, bool):
        per_observation = 1 if data.dim() == 1 else shape[1]
        if per_observation != dims:
            message = (
                f"the likelihood expects {dims}-dimensional observations, but "
                f"data of shape {list(shape)} has {per_observation} per "
                "observation"
            )
            if data.dim() == 2 and shape[0] == dims:
                message += f"; if it is [D, T], pass data.T (shape {shape[::-1]})"
            raise ValueError(message)
        if data.dim() == 1:
            data = data.unsqueeze(1)
    return data


def _requested_device(
    device: Optional[Union[str, torch.device]], likelihood_model
) -> torch.device:
    """The device the caller asked for: the likelihood's unless one is given.

    Following the likelihood, as the online detector does, means that opting
    into an accelerator once (on the likelihood) is enough.
    """
    if device is None and hasattr(likelihood_model, "device"):
        device = likelihood_model.device
    return get_device(device)


def _parse_offline_call(
    data: torch.Tensor,
    likelihood_model,
    device: Optional[Union[str, torch.device]],
    truncate: float = float("-inf"),
) -> tuple[torch.Tensor, tuple]:
    """The validated data and the likelihood of an offline function, as the
    extension takes them. Raises what the Torch backend raises for bad data,
    and ``_rust_backend.Unsupported`` for a call the extension cannot take."""
    device = _requested_device(device, likelihood_model)
    read_likelihood = parse_offline_model(likelihood_model, device, truncate)
    data = _validate_data(ensure_tensor(data, device=device), likelihood_model)
    return data, read_likelihood(data)


def _rust_log_prior(
    prior_function: Callable[[int], float], data: torch.Tensor
) -> torch.Tensor:
    """The log prior mass of the lengths ``1 .. T - 1``, as the extension
    takes it. Raises what the Torch backend raises for a bad prior."""
    n = data.shape[0]
    g, _ = _log_length_prior(prior_function, n, data.device)
    return g[1:n]


def resolve_backend(
    data: torch.Tensor,
    likelihood_model: Union[OfflineLikelihood, OnlineLikelihood],
    truncate: float = float("-inf"),
    device: Optional[Union[str, torch.device]] = None,
) -> str:
    """
    The backend that ``backend="auto"`` runs a call on.

    Pass the ``data``, the ``likelihood_model`` and, if the call has them,
    the ``truncate`` and the ``device`` of a call to
    ``offline_changepoint_detection``, ``offline_changepoint_marginals``,
    ``online_changepoint_detection`` or ``viterbi_changepoints``. The answer
    does not depend on the prior or the hazard function. An
    ``OnlineChangepointDetector`` has the answer in its ``backend``
    attribute.

    Returns
    -------
    str
        ``"rust"`` if the extension module is installed and supports the
        call, and ``"torch"`` otherwise. The Notes of each function list
        what the extension supports.

    Raises
    ------
    ValueError
        For data that every backend rejects, as the call would.

    Examples
    --------
    >>> import torch
    >>> import bayesian_changepoint_detection as bcpd
    >>> class Mine(bcpd.offline_likelihoods.StudentT):
    ...     pass
    >>> bcpd.resolve_backend(torch.zeros(5), Mine())
    'torch'
    """
    requested = _requested_device(device, likelihood_model)
    _validate_data(ensure_tensor(data, device=requested), likelihood_model)
    if isinstance(likelihood_model, OnlineLikelihood):
        call = rust_call("auto", parse_online_likelihood, likelihood_model, requested)
    else:
        call = rust_call(
            "auto", _parse_offline_call, data, likelihood_model, device, truncate
        )
    return "torch" if call is None else "rust"


def _offline_device(
    device: Optional[Union[str, torch.device]], likelihood_model
) -> torch.device:
    """Device for an offline recursion: the likelihood's unless one is given.

    The offline recursions need float64, which MPS does not support, so MPS
    falls back to the CPU with a warning (attributed to the caller of the
    public function).
    """
    device = _requested_device(device, likelihood_model)
    if device.type == "mps":
        warnings.warn(
            "MPS does not support float64; running offline changepoint "
            "detection on CPU instead.",
            stacklevel=3,
        )
        device = torch.device("cpu")
    return device


def _log_length_prior(
    prior_function: Callable[[int], float], n: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Segment-length prior of the offline model, in log space.

    Returns ``g`` and ``log_one_minus_G``, both of shape ``[n + 1]`` and
    indexed by length: ``g[l] = log g(l)`` for ``l = 1 .. n`` (a segment of
    length 0 is impossible, so ``g[0] = -inf``) and
    ``log_one_minus_G[l] = log(1 - G(l))`` with ``G(l) = sum_{i <= l} g(i)``,
    the prior probability that a segment is longer than ``l``.
    """
    g = torch.full((n + 1,), float("-inf"), device=device, dtype=torch.float64)
    for length in range(1, n + 1):
        g[length] = float(prior_function(length))
    # G[l] = log sum_{i=1}^{l} g(i) comes straight out of the cumulative sum.
    G = torch.logcumsumexp(g, dim=0)
    if n > 1 and bool(G[n - 1] > 1e-12):
        raise ValueError(
            "prior_function puts total mass "
            f"{torch.exp(G[n - 1]).item():.4g} > 1 on segment lengths "
            f"1..{n - 1}; it must be a (sub-)probability mass function on "
            "lengths. For const_prior use p < 1 / (T - 1), e.g. p = 1 / (T + 1)."
        )
    # log(1 - G(l)) for every l, stable all the way up to G = 1 (-> -inf).
    return g, torch.log(-torch.expm1(torch.clamp(G, max=0.0)))


def offline_changepoint_detection(
    data: torch.Tensor,
    prior_function: Callable[[int], float],
    likelihood_model: OfflineLikelihood,
    truncate: float = float("-inf"),
    device: Optional[Union[str, torch.device]] = None,
    *,
    backend: str = "torch",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Offline Bayesian changepoint detection using dynamic programming.

    Computes the exact posterior distribution over changepoint locations
    using the algorithm described in Fearnhead (2006).

    Parameters
    ----------
    data : torch.Tensor
        Time series data of shape [T] or [T, D] where T is time and D is dimensions.
    prior_function : callable
        Log prior probability mass of a segment length: ``prior_function(l)``
        returns ``log P(length = l)`` for ``l = 1 .. T`` (Fearnhead's ``g``).
        Use ``const_prior``, ``geometric_prior`` or ``negative_binomial_prior``
        with ``functools.partial``. The mass on lengths ``1 .. T - 1`` must not
        exceed 1 (always true for a proper distribution; for ``const_prior``
        this means ``p * (T - 1) <= 1``).
    likelihood_model : OfflineLikelihood
        Likelihood model for computing segment probabilities.
    truncate : float, optional
        Deprecated; default ``-inf`` (exact sum). A finite value reproduces
        the truncation rule of versions up to 1.1.0 and of the NumPy
        original: the sum over segment ends is cut at the first term that
        falls ``truncate`` nats below the running sum. That rule assumed the
        terms decay monotonically after a peak; they do not (for a segment
        start ``t``, ends inside the true segment can be far less likely
        than the true end, then the sequence rises again), and with
        multivariate likelihoods the cut can discard the dominant term and
        return changepoint "probabilities" far above 1. Since the segment
        likelihoods are computed for every end in one vectorized call, the
        rule also saves no work. Kept only so old results can be reproduced.
    device : str, torch.device, or None, optional
        Device to place tensors on; defaults to the likelihood's device
        (the CPU unless the likelihood was built elsewhere). MPS has no
        float64, so it falls back to the CPU with a warning.
    backend : {"torch", "rust", "auto"}, optional
        ``"torch"`` (default) runs the recursion on Torch tensors. ``"rust"``
        (experimental) runs it in the extension module
        ``_native``, on the CPU, for every class of
        ``offline_likelihoods``, with any ``prior_function``. ``"auto"``
        runs Rust if the extension is installed and supports the call, and
        Torch otherwise. See Notes.

    Returns
    -------
    Q : torch.Tensor
        Log evidence for data[t:] for each time t. Shape: [T].
    P : torch.Tensor
        Log likelihood of segment [t, s] with no changepoints. Shape: [T, T].
    Pcp : torch.Tensor
        Log probability of j-th changepoint at time t. Shape: [T-1, T-1].
        Row ``j`` sums to the probability that there are more than ``j``
        changepoints. The rows after the first one that sums to less than
        ``exp(-1000)``, 0 in float64, are left ``-inf`` (see Notes).

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>>
    >>> data = torch.randn(100)
    >>> prior_func = partial(bcpd.const_prior, p=0.01)
    >>> likelihood = bcpd.offline_likelihoods.StudentT()
    >>> Q, P, Pcp = bcpd.offline_changepoint_detection(data, prior_func, likelihood)
    >>>
    >>> # Get changepoint probabilities
    >>> changepoint_probs = torch.exp(Pcp).sum(0)
    >>> detected_changepoints = torch.where(changepoint_probs > 0.5)[0]

    Notes
    -----
    The backward recursion for ``Q`` and ``P`` takes O(T^2) time and memory.
    The changepoint table ``Pcp`` takes O(J T^2) time, where ``J`` is the
    number of rows computed. The sum of a row can only decrease with ``j``,
    so the rows after it drops below ``exp(-1000)`` are skipped. ``J`` is
    about the largest plausible number of changepoints plus a margin (for
    three clear changes, about 190 rows whatever ``T``), and at most ``T - 1``.
    From 400 observations a row is a product with the transition matrix of
    the changepoints, taken in probability space wherever float64 can hold
    it and in log space elsewhere. The table is the same to rounding, with
    the same entries finite, including those below ``exp(-745)``. The
    rounding difference grows with the size of the log likelihoods: a few
    units in the last place of ``|Q[0]|`` (log values within 2e-11 on
    standardized data with ``|Q|`` in the thousands). A row whose total is
    within rounding of ``exp(-1000)``, where the table stops, could in
    principle be kept by one loop and skipped by the other. Shorter series, a
    series that requires a gradient and the legacy ``truncate`` rule keep one
    ``logsumexp`` per row.

    Model (Fearnhead 2006, section 2): segment lengths are i.i.d. with mass
    function ``g``, except the last segment, whose length is only known to be
    at least what is observed, ``P(length >= l) = 1 - G(l - 1)`` with
    ``G(l) = sum_{i <= l} g(i)``. Segments are independent given the
    changepoints. With ``P[t, s]`` the log marginal likelihood of
    ``data[t:s+1]``, the backward recursion (eq. 2 of the paper, 0-indexed) is

        Q[t] = sum_{s=t}^{T-2} P[t, s] Q[s+1] g(s+1-t)  +  P[t, T-1] (1 - G(T-1-t))

    and the changepoint posteriors are ``Pcp[0, t] = P[0, t] Q[t+1] g(t+1) / Q[0]``
    for the first changepoint (first segment ``data[0:t+1]`` has length
    ``t + 1``) and, for the ``j``-th, a sum over the previous changepoint ``s``
    of ``Pcp[j-1, s] P[s+1, t] Q[t+1] g(t-s) / Q[s+1]``. A term whose
    ``Q[s+1]`` is 0 (a likelihood that gives every segmentation of
    ``data[s+1:]`` probability 0) is absent from the sum: no segmentation
    with positive probability has a changepoint at ``s``, so ``Pcp[j-1, s]``
    is 0 as well. Versions up to 1.3.0 evaluated that term as ``0 / 0`` and
    lost the rest of the table to it. Versions up to 1.0.x
    evaluated ``g`` at length minus one in the first row, paired ``g`` with
    the wrong segment length in the later rows, and included a "length 0"
    term in ``G``; none of that is visible with ``const_prior``, all of it is
    with the geometric and negative binomial priors.

    **What differs with** ``backend="rust"``. The return values have the same
    types, dtypes and shapes, and the same entries are finite, those below
    ``exp(-745)`` included. Log values differ by rounding: by at most 2.6e-11
    on a benchmark series of 2,000 points, where ``|Q[0]|`` is 2,883. On a
    series with level shifts of 300 standard deviations they differ by
    6.8e-8, because the prefix sums of Rust lose digits there. With
    ``MultivariateT`` the two numbers are 1.4e-11, on 1,000 points of 5
    dimensions, and 1.3e-9. With ``NormalKnownVariance`` they are 2.0e-11,
    on 2,000 points, and 4.5e-8. With ``Poisson`` the first is 2.9e-11, on
    2,000 counts. With ``IndependentFeaturesLikelihood`` and
    ``FullCovarianceLikelihood`` they are 6.8e-11, on 1,000 points of 5
    dimensions, and 4.2e-11. Otherwise:

    - Every length takes the row products, where Torch takes them from 400
      observations.
    - ``prior_function`` is called once per length, as in Torch. A value that
      is NaN raises ``ValueError``.
    - For ``StudentT``, a prior with ``alpha0``, ``beta0`` or ``kappa0``
      that is not positive and finite, or with ``mu0`` not finite, raises
      ``ValueError``. So does a series whose squared distances to its mean
      overflow float64. Torch checks none of these inputs: depending on the
      input it raises a math domain error or returns NaN, ``inf`` or
      ``-inf``.
    - For ``StudentT`` and ``NormalKnownVariance``, Rust takes the scatter
      of a segment as a difference of prefix sums of the data minus the
      mean of the series, as Torch did up to 1.3.1. The difference cancels
      in a segment far from that mean. With a noisy regime at 1e8 next to
      one at 0, the segment log likelihoods of Rust are off by up to 0.65
      nats (``StudentT``) and 12 nats (``NormalKnownVariance``) against
      exact arithmetic. Torch takes the scatter relative to the first
      observation of the segment and stays within 1.1e-13 nats
      (``StudentT``) and 4.2e-16 of the value (``NormalKnownVariance``).
    - For ``MultivariateT``, a ``dof0`` at or below ``dims - 1``, a
      ``kappa0`` that is not positive and finite, a ``mu0`` that is not
      finite and a ``Psi0`` that is not symmetric and positive definite
      raise ``ValueError``. So do a ``mu0`` that holds neither one value nor
      ``dims`` and a ``Psi0`` of another shape than ``[dims, dims]``, which
      Torch broadcasts.
    - For ``MultivariateT``, both backends take the scatter matrix of a
      segment as a sum of terms of rank one. Rust adds each term to the
      Cholesky factor of the scale matrix. Torch factors the sum, and
      where that loses digits it joins the factors of the terms with QR
      decompositions. With a regime at 1e8 next to one at 0, the log
      likelihoods of the segments that hold both regimes stay within
      8.5e-8 nats of exact arithmetic on Rust, which is 1.8e-10 of their
      value, and within 1.1e-6 nats on Torch, which is 1.3e-9.
    - For ``NormalKnownVariance``, a ``variance`` or a ``prior_variance``
      that is infinite, a ``prior_variance`` whose product with the number
      of observations is infinite, and a ``mu0`` that is not finite raise
      ``ValueError``. Torch accepts them and returns NaN or ``-inf`` for
      the segments they affect.
    - For ``Poisson``, an ``alpha0`` or a ``beta0`` that is infinite raises
      ``ValueError``, and so does an ``alpha0`` so large that
      ``alpha0 log(1 + T / beta0)`` is infinite. Torch returns NaN for an
      infinite prior. From an ``alpha0`` of about 2.6e305 its ``lgamma(alpha0)``
      raises ``OverflowError``, where Rust returns finite values.
    - For ``Poisson``, counts that sum to 2^53 or more raise ``ValueError``,
      because float64 does not hold every integer from there. Torch accepts
      them. The error for a value that is not a count names its position.
    - ``StudentT``, ``NormalKnownVariance`` and ``Poisson`` sum the log
      marginals of the dimensions of ``[T, D]`` data, as in Torch, with one
      prior for every dimension. An ``mu0`` that is a tensor of ``D``
      values raises ``ValueError``, where Torch broadcasts it. For
      ``Poisson`` the limit of 2^53 holds for the counts of each dimension.
    - For ``IndependentFeaturesLikelihood`` and
      ``FullCovarianceLikelihood``, a series whose squares overflow float64
      raises ``ValueError``. Torch returns ``-inf`` for every segment.
    - Data of shape ``[T, 0]`` raise ``ValueError``. In Torch the three
      models that sum over dimensions give them a log likelihood of 0.
    - ``likelihood_model`` is read and not updated: no statistics are cached
      on it.
    - A finite ``truncate``, data or a parameter of the likelihood that
      require a gradient, a subclass of a
      likelihood and any device but the CPU raise ``ValueError``. An MPS
      request is not moved to the CPU. A missing extension raises
      ``ImportError``. Nothing falls back to Torch.

    **What** ``backend="auto"`` **runs.** Torch, if the extension is
    missing or cannot take the call: in the cases of the last item above,
    for a parameter of the likelihood that requires a gradient or has a
    shape that only Torch broadcasts, for a ``Psi0`` that is not finite and
    symmetric, and for data of shape ``[T, 0]``. Rust for every other call. The choice reads the arguments,
    before the prior function is called, and ``resolve_backend`` returns it.
    Every other error in the list above reaches the caller: Torch does not
    run after Rust has rejected an input. The return values have the same
    types, dtypes and shapes on both backends. Their numbers and the errors
    for invalid input differ as the list above says, so they can change
    when the extension is installed or removed.

    References
    ----------
    Fearnhead, P. (2006). Exact and efficient Bayesian inference for multiple
    changepoint problems. Statistics and Computing, 16(2), 203-213.
    """
    check_backend(backend)
    legacy_truncation = math.isfinite(truncate)
    call = rust_call(
        backend, _parse_offline_call, data, likelihood_model, device, truncate
    )
    if call is not None:
        rows, likelihood = call
        return _rust_backend.offline_changepoint_detection(
            rows, _rust_log_prior(prior_function, rows), likelihood
        )
    device = _offline_device(device, likelihood_model)
    data = ensure_tensor(data, device=device)
    dtype = torch.float64

    if legacy_truncation:
        warnings.warn(
            "offline_changepoint_detection(truncate=...) is deprecated: the "
            "truncation rule can discard the dominant term of the sum over "
            "segment ends and return changepoint probabilities above 1, and "
            "it saves no computation. Leave truncate at its default (-inf) "
            "for the exact sum.",
            DeprecationWarning,
            stacklevel=2,
        )

    data = _validate_data(data, likelihood_model)
    n = data.shape[0]  # First dimension is time

    # Precompute per-dataset sufficient statistics (cumulative sums) so that
    # every pdf_rows call below is a single vectorized pass. The caller's
    # tensor is passed on unchanged (shape and dtype included): built-in
    # likelihoods re-enter setup() and hit the cache, while third-party
    # likelihoods that only implement pdf(data, t, s) see the same data they
    # would have seen before setup() existed.
    if hasattr(likelihood_model, "device"):
        likelihood_model.device = device
    setup = getattr(likelihood_model, "setup", None)
    if setup is not None:
        setup(data)

    # Initialize arrays
    Q = torch.zeros(n, device=device, dtype=dtype)
    P = torch.full((n, n), float("-inf"), device=device, dtype=dtype)

    # Segment-length prior in log space, indexed by length.
    g, log_one_minus_G = _log_length_prior(prior_function, n, device)

    # Initialize the last time point
    P[n - 1, n - 1] = likelihood_model.pdf(data, n - 1, n)
    Q[n - 1] = P[n - 1, n - 1]

    # Dynamic programming: work backwards through time. For each start point
    # t, likelihoods of all segments [t, s] are computed in one vectorized
    # call and the sum over segment ends is one logcumsumexp.
    for t in reversed(range(n - 1)):
        # row[j] = log p(data[t:t+1+j]) for j = 0 .. n-1-t
        row = likelihood_model.pdf_rows(data, t).to(device=device, dtype=dtype)
        P[t, t:] = row

        # summand[j] = P[t, t+j] + Q[t+j+1] + g[j+1] for j = 0 .. n-2-t
        summand = row[: n - 1 - t] + Q[t + 1 :] + g[1 : n - t]
        running = torch.logcumsumexp(summand, dim=0)

        # Legacy truncation (see the ``truncate`` docstring); anything
        # non-finite (the -inf default, or nan) means the full sum.
        cutoff = summand.shape[0] - 1
        if legacy_truncation:
            truncated = (summand - running) < truncate
            if bool(truncated.any()):
                cutoff = int(torch.nonzero(truncated)[0])
        P_next_cp = running[cutoff]

        # Last segment data[t:] has length n - t; its prior probability is
        # P(length >= n - t) = 1 - G(n - 1 - t).
        Q[t] = torch.logaddexp(P_next_cp, P[t, n - 1] + log_one_minus_G[n - 1 - t])

    # Compute changepoint probability matrix
    Pcp = torch.full((n - 1, n - 1), float("-inf"), device=device, dtype=dtype)

    # First changepoint at t: the first segment is data[0:t+1], length t + 1.
    if n > 1:
        Pcp[0, :] = _nan_to_neg_inf(P[0, : n - 1] + Q[1:] + g[1:n] - Q[0])

    # Subsequent changepoints. For the j-th, the sum over the previous
    # changepoint s for every t is
    #   Pcp[j, t] = logsumexp_s (Pcp[j-1, s] - Q[s+1]) + B[s+1, t],
    #   B[a, t] = P[a, t] + Q[t+1] + g(t - a + 1)  for a <= t, -inf otherwise,
    # where data[a:t+1] is the segment between the two changepoints. B does not
    # depend on j, so it is built once. A row is then a product with the
    # transition matrix exp(B[a, t] - Q[a]) wherever that is exact
    # (_TransitionRows), and one broadcast add and one logsumexp over the
    # relevant corner of B otherwise: for short series, under the legacy
    # truncation, where the "transition matrix" is not bounded by 1, and
    # under autograd, where the gradient is taken through the log-space sum
    # as before.
    transition_rows = None
    if n > 2:
        index = torch.arange(1, n - 1, device=device)
        length = (index.unsqueeze(0) - index.unsqueeze(1) + 1).clamp(min=0)
        B = P[1 : n - 1, 1 : n - 1] + Q[2:].unsqueeze(0) + g[length]
        del length
        B.masked_fill_(torch.ones_like(B, dtype=torch.bool).tril(-1), float("-inf"))
        log_space_only = (
            legacy_truncation or B.requires_grad or n < _TRANSITION_ROWS_MIN_SIZE
        )
        if not log_space_only:
            transition_rows = _TransitionRows(B, Q)
    for j in range(1, n - 1):
        # Row j-1 holds P(more than j-1 changepoints); once that is below
        # exp(-1000) every later entry is too, and exp() of all of them is
        # exactly 0 in float64 (whose smallest positive value is exp(-745)).
        if bool(torch.logsumexp(Pcp[j - 1], dim=0) < _NEGLIGIBLE_LOG_MASS):
            break
        # head is indexed by a = s + 1. Where the suffix data[a:] has zero
        # evidence (Q[a] = -inf) no segmentation has a changepoint at s, so
        # Pcp[j-1, s] is -inf too, and so is row a of B (its entries are
        # terms of the sum that defines Q[a]): the term is absent from the
        # sum. The subtraction alone would give -inf - (-inf) = NaN there.
        previous = Pcp[j - 1, j - 1 : n - 2]
        suffix = Q[j : n - 1]
        head = torch.where(torch.isneginf(suffix), suffix, previous - suffix)
        if transition_rows is None:
            row = torch.logsumexp(B[j - 1 :, j - 1 :] + head.unsqueeze(1), dim=0)
        else:
            row = transition_rows.row(j, previous, head)
        Pcp[j, j:] = _nan_to_neg_inf(row)

    return Q, P, Pcp


def offline_changepoint_marginals(
    data: torch.Tensor,
    prior_function: Callable[[int], float],
    likelihood_model: OfflineLikelihood,
    device: Optional[Union[str, torch.device]] = None,
    *,
    backend: str = "torch",
) -> torch.Tensor:
    """
    Log posterior probability of a changepoint at each index (offline).

    The same model and the same posterior as ``offline_changepoint_detection``
    (Fearnhead 2006), for the case where only the marginal probability of a
    changepoint at each index is wanted: element ``t`` is
    ``log P(a segment ends at t | data)``, which is what
    ``torch.exp(Pcp).sum(0)`` reads off the table ``Pcp`` of
    ``offline_changepoint_detection``. It is computed by one backward and one
    forward pass over the segments, in O(T^2) time, without the ``[T, T]``
    tables ``P`` and ``Pcp``: the running time does not depend on how many
    changepoints the data hold, and the memory is about ``5 T^2`` bytes up to
    ``T = 8192`` (310 MB there) and O(T) beyond, against ``48 T^2`` for
    ``offline_changepoint_detection``.

    Parameters
    ----------
    data : torch.Tensor
        Time series data of shape [T] or [T, D] where T is time and D is dimensions.
    prior_function : callable
        Log prior probability mass of a segment length, as for
        ``offline_changepoint_detection``: ``prior_function(l)`` returns
        ``log P(length = l)`` for ``l = 1 .. T``.
    likelihood_model : OfflineLikelihood
        Likelihood model for computing segment probabilities.
    device : str, torch.device, or None, optional
        Device to place tensors on; defaults to the likelihood's device
        (the CPU unless the likelihood was built elsewhere). MPS has no
        float64, so it falls back to the CPU with a warning.
    backend : {"torch", "rust", "auto"}, optional
        ``"torch"`` (default) runs the two passes on Torch tensors.
        ``"rust"`` (experimental) runs them in the extension module
        ``_native``, under the conditions and with the
        differences that ``offline_changepoint_detection`` lists. ``"auto"``
        runs Rust if the extension is installed and supports the call, and
        Torch otherwise, as that function describes. See Notes.

    Returns
    -------
    log_marginals : torch.Tensor
        Shape ``[T - 1]``, float64. ``log_marginals[t]`` is the log posterior
        probability that a changepoint falls between ``data[t]`` and
        ``data[t + 1]``: ``data[t]`` is the last observation of a segment
        and ``data[t + 1]`` the first of the next. This is the index
        convention of the columns of ``Pcp``. Each probability is in
        ``[0, 1]`` up to rounding (a log value can exceed 0 by about 1e-13
        when the probability is 1); their sum is the posterior expected number of
        changepoints.

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>>
    >>> data = torch.randn(100)
    >>> prior_func = partial(bcpd.const_prior, p=1 / 101)
    >>> log_marginals = bcpd.offline_changepoint_marginals(
    ...     data, prior_func, bcpd.offline_likelihoods.StudentT()
    ... )
    >>> detected_changepoints = torch.where(log_marginals.exp() > 0.5)[0]

    Notes
    -----
    Notation as in ``offline_changepoint_detection`` (0-indexed): ``g(l)`` is
    the prior mass of a segment of length ``l``, ``G`` its cumulative sum,
    ``P[a, t]`` the marginal likelihood of ``data[a:t+1]`` as one segment.

    Backward pass. ``Q[t] = p(data[t:] | a segment starts at t)`` is the
    recursion of Fearnhead (2006, eq. 2), the one
    ``offline_changepoint_detection`` runs:

        Q[t] = sum_{s=t}^{T-2} P[t, s] g(s+1-t) Q[s+1]  +  P[t, T-1] (1 - G(T-1-t))

    Forward pass. Let ``F[t] = p(data[0:t+1], a segment ends at t)`` for
    ``t = 0 .. T-2``. Either the segment that ends at ``t`` is the first one,
    or it starts at ``s + 1`` where an earlier segment ended at ``s``:

        F[t] = P[0, t] g(t+1)  +  sum_{s=0}^{t-1} F[s] P[s+1, t] g(t-s)

    Segments are independent given the changepoints (the product partition
    structure the paper's recursions rest on), so the data after a
    changepoint at ``t`` contribute ``Q[t+1]`` whatever came before, and
    ``Q[0]`` is the evidence of all the data:

        P(a segment ends at t | data) = F[t] Q[t+1] / Q[0]

    The paper states the backward recursion and, from it, the distribution of
    the first changepoint, ``P[0, t] g(t+1) Q[t+1] / Q[0]``, and of each
    changepoint given the previous one, ``P[s+1, t] g(t-s) Q[t+1] / Q[s+1]``
    (the two formulas behind the rows of ``Pcp``). The forward recursion is
    their sum over the changepoint's rank: with ``F_j[t]`` the part of
    ``F[t]`` in which exactly ``j`` changepoints precede ``t``,
    ``exp(Pcp[j, t]) = F_j[t] Q[t+1] / Q[0]`` by induction on ``j``, and
    ``F = sum_j F_j``. Hence, exactly,

        exp(log_marginals) == exp(Pcp).sum(0)

    up to rounding (about ``1e-12`` in practice). (Up to 1.3.0 the table
    lost its rows after the first when a likelihood gave some suffix
    ``data[t:]`` zero evidence, and its column sums were too small there;
    this function has no division by ``Q[t]`` and always matched the
    enumeration of all segmentations.) ``Pcp`` has a row for every
    possible rank (``T - 1`` of them) and leaves out only rows whose total
    mass is below ``exp(-1000)``, so its column sum is not capped at a number
    of changepoints: both are the full posterior marginal. In log space the
    two can differ where the marginal itself is below about ``exp(-700)``,
    since ``exp(Pcp)`` underflows to 0 there and this function does not.

    Both passes stay in log space and in float64. Each takes the likelihood
    of all segments with a given start in one ``pdf_rows`` call and consumes
    it at once (the forward pass adds the contribution of start ``a`` to
    every ``F[t]`` with ``t >= a``; ``F[a - 1]`` is complete by then), so no
    ``[T, T]`` table is needed. Up to ``T = 8192`` the backward pass keeps
    its rows for the forward pass; for a longer series the forward pass
    evaluates the likelihood a second time instead, which gives the same
    values, takes 1.4 to 1.7 times as long and needs O(T) memory.

    ``offline_changepoint_detection`` remains the function to use for the
    evidence ``Q``, the segment table ``P`` (``segment_statistics`` needs
    it) or the distribution of the ``j``-th changepoint.

    With ``backend="rust"`` the forward pass always evaluates the likelihood
    a second time, so the memory is O(T) at every length. It also leaves out
    of each sum the terms that are ``exp(-50)`` times the sum so far. ``T``
    such terms change a log value by at most ``2e-22 T``, which is below its
    rounding. The log marginals of the two backends differ by at most
    2.7e-12 on benchmark series: ``StudentT`` up to 4,000 points and
    ``MultivariateT`` on 5 dimensions up to 1,000. With
    ``NormalKnownVariance`` and ``Poisson`` up to 4,000 points they differ
    by at most 4.4e-11. With ``IndependentFeaturesLikelihood`` and
    ``FullCovarianceLikelihood`` on 5 dimensions up to 1,000 points they
    differ by at most 8.2e-12, and with the first three models on 5
    dimensions up to 4,000 points by at most 9.5e-11.

    References
    ----------
    Fearnhead, P. (2006). Exact and efficient Bayesian inference for multiple
    changepoint problems. Statistics and Computing, 16(2), 203-213.
    """
    check_backend(backend)
    call = rust_call(backend, _parse_offline_call, data, likelihood_model, device)
    if call is not None:
        rows, likelihood = call
        return _rust_backend.offline_changepoint_marginals(
            rows, _rust_log_prior(prior_function, rows), likelihood
        )
    device = _offline_device(device, likelihood_model)
    data = ensure_tensor(data, device=device)
    dtype = torch.float64

    data = _validate_data(data, likelihood_model)
    n = data.shape[0]  # First dimension is time
    # As in offline_changepoint_detection: sufficient statistics once per
    # dataset, on the device the recursion runs on.
    if hasattr(likelihood_model, "device"):
        likelihood_model.device = device
    setup = getattr(likelihood_model, "setup", None)
    if setup is not None:
        setup(data)

    g, log_one_minus_G = _log_length_prior(prior_function, n, device)
    if n == 1:  # no position for a changepoint
        return torch.empty(0, device=device, dtype=dtype)

    def prior_times_likelihood(t: int) -> tuple[torch.Tensor, torch.Tensor]:
        # row[j] = log p(data[t:t+1+j]) for j = 0 .. n-1-t. Returns
        # terms[j] = P[t, t+j] + g(j+1) for j = 0 .. n-2-t (a new tensor: the
        # row belongs to the likelihood) and P[t, n-1].
        row = likelihood_model.pdf_rows(data, t).to(device=device, dtype=dtype)
        return row[: n - 1 - t] + g[1 : n - t], row[n - 1 - t]

    # Both passes need P[t, s] + g(s-t+1) for every t <= s < n-1: 4 T^2 bytes.
    # Up to the budget the backward pass keeps them for the forward pass;
    # beyond it the forward pass evaluates the likelihood again, which gives
    # the same numbers in O(T) memory.
    keep = 4 * n * (n - 1) <= _MARGINALS_CACHE_BYTES
    kept: list = [None] * (n - 1)

    # Backward pass: Q[t] = log p(data[t:] | a segment starts at t).
    Q = torch.empty(n, device=device, dtype=dtype)
    Q[n - 1] = likelihood_model.pdf(data, n - 1, n)
    for t in reversed(range(n - 1)):
        terms, whole = prior_times_likelihood(t)
        if keep:
            kept[t] = terms
        # The last segment data[t:] has prior mass P(length >= n - t).
        Q[t] = torch.logaddexp(
            torch.logsumexp(terms + Q[t + 1 :], dim=0),
            whole + log_one_minus_G[n - 1 - t],
        )

    # Forward pass: F[t] = log p(data[0:t+1], a segment ends at t). Start
    # ``a`` adds F[a-1] + P[a, t] + g(t-a+1) to every t >= a (F[-1] = 0: a
    # segment starts at 0 with probability 1); F[a-1] has by then received
    # every start below a, so it is final.
    F = torch.full((n - 1,), float("-inf"), device=device, dtype=dtype)
    for a in range(n - 1):
        terms = kept[a] if keep else prior_times_likelihood(a)[0]
        kept[a] = None
        if a > 0:
            terms = terms + F[a - 1]
        if terms.requires_grad:
            # autograd: no in-place update of values the graph still needs
            F = torch.cat([F[:a], torch.logaddexp(F[a:], terms)])
        else:
            tail = F[a:]
            torch.logaddexp(tail, terms, out=tail)

    return _nan_to_neg_inf(F + Q[1:] - Q[0])


def online_changepoint_detection(
    data: torch.Tensor,
    hazard_function: Callable[[torch.Tensor], torch.Tensor],
    likelihood_model: OnlineLikelihood,
    device: Optional[Union[str, torch.device]] = None,
    *,
    backend: str = "torch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Online Bayesian changepoint detection with run length filtering.

    Processes data sequentially, maintaining a posterior distribution over
    run lengths (time since last changepoint) as described in Adams & MacKay (2007).

    Parameters
    ----------
    data : torch.Tensor
        Time series data of shape [T] or [T, D] where T is time and D is dimensions.
    hazard_function : callable
        Function that takes run length tensor and returns hazard probabilities.
        Should accept torch.Tensor of run lengths and return torch.Tensor of same shape.
    likelihood_model : OnlineLikelihood
        Online likelihood model that maintains sufficient statistics.
    device : str, torch.device, or None, optional
        Device to place tensors on.
    backend : {"torch", "rust", "auto"}, optional
        ``"torch"`` (default) runs the recursion on Torch tensors. ``"rust"``
        (experimental) runs it in the extension module
        ``_native``, on the CPU, for the ``StudentT``,
        ``NormalKnownVariance``, ``Poisson`` or ``MultivariateT`` of
        ``online_likelihoods`` and any hazard function. ``"auto"`` runs
        Rust if the extension is installed and supports the call, and Torch
        otherwise. See Notes.

    Returns
    -------
    R : torch.Tensor
        Run length posterior. ``R[r, t]`` is ``P(run length = r | x_0..x_{t-1})``,
        i.e. column ``t`` is the posterior after ``t`` observations; column 0
        is the prior (all mass at run length 0). Shape: ``[T+1, T+1]``.
    map_run_lengths : torch.Tensor
        ``argmax`` of each column of ``R``: the most likely run length after
        ``t`` observations. Shape: ``[T+1]``, dtype ``long``. A changepoint
        shows up as a drop in this sequence; ``get_map_changepoints`` turns
        the drops into segment start indices, and
        ``changepoint_probabilities`` gives a calibrated probability per
        position at a chosen detection lag.

    Raises
    ------
    ValueError
        If, after an observation, no run length has a finite, positive
        probability: its predictive density is zero or not finite under
        every run length. An observation does that if its squared distance
        to the mean overflows float32 (with ``StudentT`` and ``beta=0.1``,
        a distance of about 1e19), and so does a prior that is no
        distribution. Up to 1.3.1 the posterior was zeros or NaN from that
        column on. A hazard value outside ``[0, 1]`` is not checked for,
        and raises the same error where it makes a probability NaN.

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>>
    >>> _ = torch.manual_seed(0)
    >>> data = torch.cat([torch.randn(80), torch.randn(80) + 5])
    >>> hazard_func = partial(bcpd.constant_hazard, 100)  # Expected run length = 100
    >>> likelihood = bcpd.online_likelihoods.StudentT(
    ...     alpha=0.1, beta=0.01, kappa=1, mu=0, device="cpu"
    ... )
    >>> R, map_run_lengths = bcpd.online_changepoint_detection(
    ...     data, hazard_func, likelihood, device="cpu"
    ... )
    >>> bcpd.get_map_changepoints(R)
    tensor([80])
    >>> bcpd.changepoint_probabilities(R, lag=10)[80] > 0.85
    tensor(True)

    Notes
    -----
    This algorithm has O(T^2) time complexity but is naturally online and can
    process streaming data. The recursion (Adams & MacKay 2007, algorithm 1)
    runs on log probabilities in float32 and normalizes each column, and
    ``R`` holds their exponentials. A predictive density below the float32
    range of probabilities (about ``exp(-103)``) therefore keeps its run
    length in the recursion. Up to 1.3.1 the recursion multiplied
    probabilities, and such a density made the posterior zeros or wrong.

    **Why the second return value is a run length and not a probability.**
    Under the Adams & MacKay recursion the posterior probability of run
    length 0 after each observation, ``R[0, t]``, is the hazard evaluated
    under the *previous* run-length distribution; with a constant hazard it
    is identically ``1/lam`` and carries no information about the data. The
    evidence for a changepoint at position ``tau`` accumulates in the
    following columns as mass at run length ``k`` in column ``tau + k``.
    Versions 1.0.x returned the un-normalized ``R[0, t]`` under the name
    ``changepoint_probs``; that quantity could not detect changepoints. Version
    1.1.0 restored the pre-1.0 return value (the MAP run length) and added
    ``changepoint_probabilities`` for the lagged probability.

    **What differs with** ``backend="rust"``. The return values have the same
    types, dtypes and shapes. Probabilities differ by float32 rounding, which
    grows with the run length: by 9.5e-6 on a benchmark series of 1,000
    points, and by 7.2e-5 on one of 5,000. Otherwise:

    - A prior with ``alpha``, ``beta`` or ``kappa`` that is not positive and
      finite, or with ``mu`` not finite, raises ``ValueError`` before any
      observation. Torch does not check the prior and raises at the first
      observation whose densities are not finite.
    - For ``MultivariateT`` the same holds for ``dof0`` at or below
      ``dims - 1`` and for a ``scale_inv0`` that is not positive definite,
      where Torch adds jitter and runs, or raises ``LinAlgError``. Rust
      updates the Cholesky factor of each run length, so it adds no jitter
      and raises no ``LinAlgError`` later in the series, as Torch can.
    - ``NormalKnownVariance`` and ``Poisson`` also raise ``ValueError`` for a
      parameter that is not finite, and ``NormalKnownVariance`` for a
      ``variance`` or a ``prior_variance`` whose reciprocal is outside
      float32. The classes accept those.
    - The ``Poisson`` density is computed in float64 and then rounded. Torch
      computes it in float32, where two ``lgamma`` terms cancel, so the
      backends differ by more: up to 8.2e-4 on a benchmark series of 5,000
      counts. A value
      that is not a count raises ``ValueError`` that names its position.
    - ``likelihood_model`` is read and not updated.
    - ``partial(constant_hazard, lam)`` is read as the number ``lam``. Any
      other ``hazard_function`` is called once, on the run lengths
      ``0 .. T - 1``, and the recursion runs on the table of its values,
      rounded to float32 as in Torch. Torch calls it before every
      observation, so the backends agree only if its value at a run length
      depends on nothing else. ``negative_binomial_hazard`` is such a
      function, and with it the probabilities differ by 9.8e-6 on a
      benchmark series of 1,000 points.
    - A hazard outside ``[0, 1]`` or NaN raises ``ValueError`` that names
      the run length, before any observation. So does a hazard function
      that returns neither one value nor one per run length.
    - Any other likelihood or device raises ``ValueError``, and a
      missing extension raises ``ImportError``. Neither falls back to Torch.

    **What** ``backend="auto"`` **runs.** Torch, if the extension is
    missing, for a subclass of a likelihood and for any device but the CPU.
    Rust for every other call. The choice reads the arguments before any
    observation, and ``resolve_backend`` returns it. Every other error in
    the list above reaches the caller: Torch does not run after Rust has
    rejected an input. The return values have the same types, dtypes and
    shapes on both backends. Their numbers, the errors for invalid input
    and whether ``likelihood_model`` is updated differ as the list above
    says, so they can change when the extension is installed or removed.

    References
    ----------
    Adams, R. P., & MacKay, D. J. (2007). Bayesian online changepoint detection.
    arXiv preprint arXiv:0710.3742.
    """
    check_backend(backend)
    # Keep the likelihood model's device authoritative when none is given, and
    # move everything (model state, data, run-length matrix) to one device so
    # mixed CPU/GPU inputs cannot collide mid-recursion.
    if device is None and hasattr(likelihood_model, "device"):
        device = likelihood_model.device
    device = get_device(device)
    model = rust_call(backend, parse_model, hazard_function, likelihood_model, device)
    if model is not None:
        data = _validate_data(ensure_tensor(data, device=device), likelihood_model)
        return _rust_backend.online_changepoint_detection(data, model)
    # Validate before touching the caller's model, so a rejected input
    # leaves it where it was.
    data = ensure_tensor(data, device=device)
    data = _validate_data(data, likelihood_model)
    if hasattr(likelihood_model, "to"):
        likelihood_model.to(device)
    T = data.shape[0]  # First dimension is time

    # Rows, not columns: each posterior write is then contiguous.
    R_by_time = torch.zeros(T + 1, T + 1, device=device, dtype=torch.float32)
    R_by_time[0, 0] = 1.0  # Initially, run length is 0 with probability 1
    # The recursion keeps log probabilities. R stores their exponentials.
    log_posterior = torch.zeros(1, device=device, dtype=torch.float32)

    # Process each data point sequentially
    for t in range(T):
        x = data[t]  # a scalar for [T] data, a [D] vector for [T, D]

        # log p(x_t | x_{1:t-1}, r_{t-1}) for all possible run lengths
        pred_log_probs = likelihood_model.pdf(x)

        # Evaluate hazard function for current run lengths
        run_lengths = torch.arange(t + 1, device=device, dtype=torch.float32)
        # A hazard built with its own `device=` may live elsewhere; follow R.
        # as_tensor also accepts a Python float or a NumPy array (a no-op for
        # a tensor already on `device` in float32).
        H = torch.as_tensor(
            hazard_function(run_lengths), dtype=torch.float32, device=device
        )

        # Column t + 1 of the returned matrix R is row t + 1 here.
        log_posterior = _log_run_length_update(log_posterior, pred_log_probs, H, t)
        R_by_time[t + 1, : t + 2] = torch.exp(log_posterior)

        # Update likelihood model parameters with new observation
        likelihood_model.update_theta(x, t=t)

    # Transpose in place: only the lower triangle was written.
    R = R_by_time
    for i in range(T):
        R[i, i + 1 :] = R[i + 1 :, i]
        R[i + 1 :, i] = 0
    map_run_lengths = torch.argmax(R, dim=0)
    return R, map_run_lengths


def changepoint_probabilities(R: torch.Tensor, lag: int = 10) -> torch.Tensor:
    """
    Probability that a new segment started at each position, judged ``lag``
    observations later.

    ``result[tau] = R[lag, tau + lag]``: the posterior probability, after
    observing ``x_0 .. x_{tau+lag-1}``, that the current run length is exactly
    ``lag``, which is the event "the segment containing the latest point began
    at ``tau``". This is the quantity the original notebook plotted as
    ``R[Nw, Nw:]`` and the natural online detector with a fixed decision delay.

    Parameters
    ----------
    R : torch.Tensor
        Run length posterior from ``online_changepoint_detection``.
    lag : int, optional
        Detection delay in observations (default 10). ``lag=0`` gives the
        run-length-0 posterior, which under a constant hazard equals the hazard
        rate for every ``tau >= 1`` (and 1 at ``tau = 0``, the prior) and is
        therefore uninformative; use ``lag >= 1``.

    Returns
    -------
    torch.Tensor
        Shape ``[T + 1 - lag]``; entry ``tau`` refers to data index ``tau``.
        The last ``lag`` positions cannot be judged yet and are not returned.

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>> _ = torch.manual_seed(0)
    >>> data = torch.cat([torch.randn(80), torch.randn(80) + 5])
    >>> R, _ = bcpd.online_changepoint_detection(
    ...     data,
    ...     partial(bcpd.constant_hazard, 100),
    ...     bcpd.online_likelihoods.StudentT(),
    ... )
    >>> probs = bcpd.changepoint_probabilities(R, lag=10)
    >>> torch.where(probs[1:] > 0.5)[0] + 1  # position 0 always starts a segment
    tensor([80])
    """
    if lag < 0 or lag >= R.shape[0]:
        raise ValueError(f"lag must be in [0, {R.shape[0] - 1}], got {lag}")
    n_cols = R.shape[1]
    return R[lag, lag:n_cols]


def get_map_changepoints(
    R: torch.Tensor,
    threshold: Optional[float] = None,
    min_separation: int = 0,
) -> torch.Tensor:
    """
    Segment start indices implied by the MAP run-length path.

    After ``t`` observations the MAP run length ``r_t = argmax R[:, t]`` says
    the current segment began at data index ``t - r_t``. Whenever that implied
    start moves forward (the MAP run length drops), a changepoint is
    reported at the new start. This is the classic BOCPD decision rule.
    Versions before 1.0 returned the MAP run lengths as ``maxes``.

    Parameters
    ----------
    R : torch.Tensor
        Run length posterior from ``online_changepoint_detection``.
    threshold : float, optional
        Deprecated and ignored. Earlier versions thresholded ``R[0, :]``, which
        is not a changepoint signal (see ``online_changepoint_detection``).
        For a thresholded probability use ``changepoint_probabilities``.
    min_separation : int, optional
        When the posterior is split between two nearby starts the MAP path can
        flip between them and both get reported. Starts closer than this many
        observations to an earlier reported start are dropped (default 0:
        report every distinct start).

    Returns
    -------
    torch.Tensor
        Sorted data indices at which a new segment starts (``long``). Index 0
        is never reported.

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>> _ = torch.manual_seed(0)
    >>> data = torch.cat([torch.randn(80), torch.randn(80) + 5])
    >>> R, _ = bcpd.online_changepoint_detection(
    ...     data,
    ...     partial(bcpd.constant_hazard, 100),
    ...     bcpd.online_likelihoods.StudentT(),
    ... )
    >>> bcpd.get_map_changepoints(R, min_separation=10)
    tensor([80])
    """
    if threshold is not None:
        warnings.warn(
            "get_map_changepoints(threshold=...) is ignored: R[0, :] is not a "
            "changepoint probability. Use changepoint_probabilities(R, lag) "
            "for a thresholded detector.",
            DeprecationWarning,
            stacklevel=2,
        )
    n_cols = R.shape[1]
    map_run_lengths = torch.argmax(R, dim=0)
    columns = torch.arange(n_cols, device=R.device)
    segment_start = columns - map_run_lengths  # implied start after t obs
    # A changepoint is a forward move of the implied start. Report each
    # distinct start once, at the first column that implies it.
    moved = torch.zeros(n_cols, dtype=torch.bool, device=R.device)
    moved[1:] = segment_start[1:] > segment_start[:-1]
    starts = segment_start[moved]
    starts = torch.unique(starts[starts > 0])
    if min_separation > 0 and starts.numel() > 1:
        kept = [starts[0]]
        for candidate in starts[1:]:
            if candidate - kept[-1] >= min_separation:
                kept.append(candidate)
        starts = torch.stack(kept)
    return starts


def compute_run_length_posterior(
    data: torch.Tensor,
    hazard_function: Callable[[torch.Tensor], torch.Tensor],
    likelihood_model: OnlineLikelihood,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """
    Compute the full run length posterior distribution.

    This is a convenience function that returns just the run length
    posterior from online changepoint detection.

    Parameters
    ----------
    data : torch.Tensor
        Time series data.
    hazard_function : callable
        Hazard function for changepoint prior.
    likelihood_model : OnlineLikelihood
        Online likelihood model.
    device : str, torch.device, or None, optional
        Device to place tensors on.

    Returns
    -------
    torch.Tensor
        Run length posterior distribution R[r, t].

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>> R = bcpd.compute_run_length_posterior(
    ...     torch.randn(50),
    ...     partial(bcpd.constant_hazard, 100),
    ...     bcpd.online_likelihoods.StudentT(),
    ... )
    >>> R.shape
    torch.Size([51, 51])
    """
    R, _ = online_changepoint_detection(data, hazard_function, likelihood_model, device)
    return R


def viterbi_changepoints(
    data: torch.Tensor,
    hazard_function: Callable[[torch.Tensor], torch.Tensor],
    likelihood_model: OnlineLikelihood,
    device: Optional[Union[str, torch.device]] = None,
    *,
    backend: str = "torch",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Most probable run-length path (Viterbi / max-product) under the BOCPD model.

    ``online_changepoint_detection`` marginalizes over paths and returns the
    posterior of the run length at each step. This function instead keeps,
    for every run length, only the single best path leading to it, and
    returns the jointly most probable sequence of run lengths, i.e. the MAP
    segmentation of the series under the same model (hazard prior on
    segment boundaries, conjugate predictive likelihood within a segment).

    Parameters
    ----------
    data : torch.Tensor
        Time series of shape ``[T]`` or ``[T, D]``.
    hazard_function : callable
        Maps a tensor of run lengths to changepoint probabilities.
    likelihood_model : OnlineLikelihood
        Fresh online likelihood model (it is consumed by this call).
    device : str, torch.device, or None, optional
        Device to place tensors on; defaults to the likelihood's device.
    backend : {"torch", "rust", "auto"}, optional
        ``"torch"`` (default) runs the recursion on Torch tensors. ``"rust"``
        (experimental) runs it in the extension module ``_native``, on the
        CPU, for the ``StudentT``, ``NormalKnownVariance``, ``Poisson`` or
        ``MultivariateT`` of ``online_likelihoods`` and any hazard function.
        ``"auto"`` runs Rust if the extension is installed and supports the
        call, and Torch otherwise, as ``online_changepoint_detection``
        describes. See Notes.

    Returns
    -------
    run_lengths : torch.Tensor
        Shape ``[T + 1]``, dtype ``long``. ``run_lengths[t]`` is the run
        length on the best path after ``t`` observations, with the same
        meaning as the row index of ``R``: ``0`` means the segment ending
        with ``data[t - 1]`` is closed and a new one starts at ``data[t]``.
    changepoints : torch.Tensor
        Data indices at which a new segment starts on the best path
        (``t >= 1`` with ``run_lengths[t] == 0``), dtype ``long``; the same
        convention as ``get_map_changepoints``.

    Examples
    --------
    >>> import torch
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>> _ = torch.manual_seed(0)
    >>> data = torch.cat([torch.randn(80), torch.randn(80) + 5])
    >>> run_lengths, changepoints = bcpd.viterbi_changepoints(
    ...     data,
    ...     partial(bcpd.constant_hazard, 100),
    ...     bcpd.online_likelihoods.StudentT(0.1, 0.01, 1, 0, device="cpu"),
    ...     device="cpu",
    ... )
    >>> changepoints
    tensor([80])

    Notes
    -----
    Same recursion as the forward pass with ``max`` in place of ``sum``:

        V[r + 1, t + 1] = V[r, t] + log p(x_t | r) + log(1 - H(r))
        V[0, t + 1]     = max_r V[r, t] + log p(x_t | r) + log H(r)

    in log space, vectorized over ``r`` at each step (O(T) per observation,
    O(T^2) total, like the forward pass). Versions 1.0.x summed over ``r``
    in the second line, which is neither the forward pass nor Viterbi, and
    looped over ``r`` in Python.

    **What differs with** ``backend="rust"``. The return values have the same
    types, dtypes and shapes. On both backends a tie goes to the smallest
    run length. On the benchmark series of 1,000 and 5,000 points the two
    return the same path with every likelihood. Otherwise:

    - The scores and the statistics of the likelihood are float64. Torch
      keeps both in float32, so its path can differ from the best one where
      two paths are closer than the rounding of its scores.
    - Rust subtracts the largest log density of each observation from all
      of them, which changes no maximum. Torch adds the densities as they
      are. If they are large, its float32 scores lose the logarithm of the
      hazard: the growth of a run ties with its end, and the path ends with
      a changepoint at index ``T``. ``NormalKnownVariance`` with unit
      variances does that for data 1e5 away from the prior mean.
    - An observation that no run length can score raises ``ValueError``:
      every log density is ``-inf``, or one is NaN. Torch returns a path
      with a changepoint at every index from that observation on. With
      ``StudentT`` and ``beta=0.1`` that is a distance to the mean of about
      1e19 on Torch, where the float64 statistics of Rust still score it.
    - Rust keeps one predecessor per observation, in ``O(T)`` memory. Torch
      fills two tables of ``(T + 1)^2`` entries, 12 bytes per entry.
    - The prior, the hazard function, the likelihood and the device are
      read and checked as ``online_changepoint_detection`` does with
      ``backend="rust"``, whose Notes list the cases. In short: an invalid
      prior, a hazard outside ``[0, 1]`` or NaN, another likelihood or
      device raise ``ValueError`` before any observation, a missing
      extension raises ``ImportError``, and ``likelihood_model`` is not
      updated. For a hazard outside ``[0, 1]`` Torch returns a path.
    """
    # Same device policy as online_changepoint_detection: the model's device
    # is authoritative when none is given, and the model (prior tensors
    # included), the data and the tables all move to that one device.
    check_backend(backend)
    if device is None and hasattr(likelihood_model, "device"):
        device = likelihood_model.device
    device = get_device(device)
    model = rust_call(backend, parse_model, hazard_function, likelihood_model, device)
    if model is not None:
        data = _validate_data(ensure_tensor(data, device=device), likelihood_model)
        return _rust_backend.viterbi_changepoints(data, model)
    # Validate before touching the caller's model, so a rejected input
    # leaves it where it was.
    data = ensure_tensor(data, device=device)
    data = _validate_data(data, likelihood_model)
    if hasattr(likelihood_model, "to"):
        likelihood_model.to(device)
    T = data.shape[0]

    V = torch.full((T + 1, T + 1), float("-inf"), device=device, dtype=torch.float32)
    backpointers = torch.zeros((T + 1, T + 1), device=device, dtype=torch.long)
    V[0, 0] = 0.0

    for t in range(T):
        x = data[t]
        log_pred = likelihood_model.pdf(x).to(
            device=device, dtype=torch.float32
        )  # [t+1]
        run_lengths = torch.arange(t + 1, device=device, dtype=torch.float32)
        H = torch.as_tensor(
            hazard_function(run_lengths), dtype=torch.float32, device=device
        )
        scores = V[: t + 1, t] + log_pred  # best path into each r, times x_t

        # Growth: r -> r + 1, no changepoint.
        V[1 : t + 2, t + 1] = scores + torch.log1p(-H)
        backpointers[1 : t + 2, t + 1] = torch.arange(t + 1, device=device)

        # Changepoint: every r -> 0; keep only the best predecessor.
        cp_scores = scores + torch.log(H)
        best = torch.argmax(cp_scores)
        V[0, t + 1] = cp_scores[best]
        backpointers[0, t + 1] = best

        likelihood_model.update_theta(x, t=t)

    # Backtrack from the best final run length.
    path = torch.zeros(T + 1, device=device, dtype=torch.long)
    path[T] = torch.argmax(V[:, T])
    for t in range(T, 0, -1):
        path[t - 1] = backpointers[path[t], t]

    changepoints = torch.where(path[1:] == 0)[0] + 1
    return path, changepoints
