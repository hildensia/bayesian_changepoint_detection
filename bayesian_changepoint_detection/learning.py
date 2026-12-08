"""
Hyperparameter learning for online (BOCPD) changepoint detection.

Turner, Saatci & Rasmussen (2009) fit the hazard and the prior
hyperparameters of Adams & MacKay's online detector by maximizing the log
marginal likelihood of the data, which the run-length recursion produces as
a sum of one-step predictive log densities (their eq. 3):

``log p(x_1:T | theta) = sum_t log p(x_t | x_1:t-1, theta)``.

``online_log_evidence`` computes that quantity in float64, differentiable
in the hyperparameters; ``fit_online_hyperparameters`` maximizes it with
autograd and L-BFGS where the paper used hand-written derivatives and
conjugate gradients. Neither touches ``online_changepoint_detection`` or
the likelihood classes: the fitted values are plain numbers to pass to
them.

Supported: the univariate online likelihoods ``StudentT``, ``Poisson`` and
``NormalKnownVariance``, with the constant hazard ``1 / lam``.
"""

import functools
import inspect
import math
import numbers
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch

from . import online_likelihoods
from .device import get_device
from .hazard_functions import constant_hazard

_LOG_2PI = math.log(2.0 * math.pi)

Number = Union[float, torch.Tensor]

# Positive hyperparameters this far inside float32's range (about 1.2e-38
# to 3.4e38) keep their squares and products representable there.
_FLOAT32_SAFE = (1e-15, 1e15)


@dataclass(frozen=True)
class _Segments:
    """Every segment ``data[s:e]``, ``0 <= s < e <= T``, flattened in the
    order the forward recursion reads them: by end ``e``, then start ``s``.
    The block for end ``e`` holds ``e`` entries (``s = 0 .. e - 1``)."""

    T: int
    start: torch.Tensor  # long
    end: torch.Tensor  # long
    length: torch.Tensor  # float64, end - start

    @classmethod
    def of(cls, T: int, device: torch.device) -> "_Segments":
        end = torch.repeat_interleave(
            torch.arange(1, T + 1, device=device),
            torch.arange(1, T + 1, device=device),
        )
        block = torch.arange(T * (T + 1) // 2, device=device)
        start = block - (end * (end - 1)) // 2
        return cls(T, start, end, (end - start).to(torch.float64))

    def sums(self, values: torch.Tensor) -> torch.Tensor:
        """``values[s:e].sum()`` for every segment, from one prefix sum."""
        prefix = torch.cat([values.new_zeros(1), torch.cumsum(values, dim=0)])
        return prefix[self.end] - prefix[self.start]


# Log marginal likelihood of every segment under each conjugate model. The
# statistics depend on the data only and are computed once per fit; the
# marginal is a function of the statistics and the hyperparameters (0-dim
# float64 tensors), so autograd differentiates through it.


def _gaussian_statistics(x: torch.Tensor, segments: _Segments) -> dict:
    """Length, mean and within-segment sum of squares of every segment.

    The data are centered first (both models are translation-equivariant:
    shifting the data and ``mu`` together leaves the marginal unchanged).
    The sum of squares is accumulated with Welford's update, growing every
    segment by one point per step, rather than as a difference of prefix
    sums: a prefix-sum difference loses the within-segment variance when
    the levels of a series are far apart compared with its noise (levels
    1e6 apart with noise 0.01 put the error at 0.1 nats). Data only, so
    this runs once per fit; ``T`` steps of vector operations."""
    T = segments.T
    shift = x.mean()
    d = x - shift
    mean = torch.empty_like(segments.length)
    sum_sq = torch.empty_like(segments.length)
    starts = torch.arange(T, device=x.device)
    running_mean = torch.zeros(T, dtype=x.dtype, device=x.device)
    running_sq = torch.zeros(T, dtype=x.dtype, device=x.device)
    for length in range(1, T + 1):
        # Segments [s, s + length) for s = 0 .. T - length.
        count = T - length + 1
        s = starts[:count]
        new = d[length - 1 :]
        delta = new - running_mean[:count]
        running_mean = running_mean[:count] + delta / length
        running_sq = running_sq[:count] + delta * (new - running_mean)
        end = s + length
        flat = end * (end - 1) // 2 + s
        mean[flat] = running_mean
        sum_sq[flat] = running_sq
    return {"n": segments.length, "mean": mean, "sum_sq": sum_sq, "shift": shift}


def _log_gamma_ratio(a: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """``lgamma(a + h) - lgamma(a)`` for ``a > 0``, ``h >= 0``, without the
    cancellation of the direct difference when ``a`` is large (at ``a =
    1e17`` each ``lgamma`` is near 4e18 and float64 rounding alone is
    hundreds of nats). Above ``a = 20`` it uses Stirling's series,

    ``(a - 1/2) log1p(h / a) + h log(a + h) - h + s(a + h) - s(a)``,

    ``s(z) = 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5) - 1/(1680 z^7)``, whose
    truncation error is below 1e-14 there."""

    def s(z):
        return 1 / (12 * z) - 1 / (360 * z**3) + 1 / (1260 * z**5) - 1 / (1680 * z**7)

    large = a > 20
    # Each branch sees only arguments valid for it, so the branch torch.where
    # discards cannot overflow and put a NaN into the gradient.
    a_large = torch.where(large, a, 21.0)
    a_small = torch.where(large, 1.0, a)
    stirling = (
        (a_large - 0.5) * torch.log1p(h / a_large)
        + h * torch.log(a_large + h)
        - h
        + s(a_large + h)
        - s(a_large)
    )
    direct = torch.lgamma(a_small + h) - torch.lgamma(a_small)
    return torch.where(large, stirling, direct)


def _student_t_marginal(stats: dict, alpha, beta, kappa, mu) -> torch.Tensor:
    """Normal-Gamma marginal likelihood (Murphy 2007, eq. 95),

    ``lgamma(alpha_n) - lgamma(alpha) + alpha log(beta) - alpha_n log(beta_n)
    + 1/2 log(kappa / kappa_n) - n/2 log(2 pi)``,

    written with ``beta_n = beta + growth`` as ``-alpha log1p(growth /
    beta) - n/2 log(beta_n)`` and ``kappa_n = kappa + n`` as ``-1/2
    log1p(n / kappa)``, so it stays accurate as ``alpha``, ``beta`` and
    ``kappa`` grow (the limit of a known variance and mean)."""
    n = stats["n"]
    deviation = stats["mean"] - (mu - stats["shift"])
    growth = stats["sum_sq"] / 2 + kappa * n * deviation**2 / (2 * (kappa + n))
    return (
        _log_gamma_ratio(alpha, n / 2)
        - alpha * torch.log1p(growth / beta)
        - n / 2 * torch.log(beta + growth)
        - 0.5 * torch.log1p(n / kappa)
        - n / 2 * _LOG_2PI
    )


def _normal_known_variance_marginal(
    stats: dict, variance, mu, prior_variance
) -> torch.Tensor:
    """Normal marginal with the mean integrated out: the segment is jointly
    Normal with covariance ``variance I + prior_variance 1 1^T`` (Murphy
    2007, section 2); with ``c = variance + n prior_variance``,

    ``-n/2 log(2 pi variance) - 1/2 log1p(n prior_variance / variance)
    - sum_sq / (2 variance) - n (mean - mu)^2 / (2 c)``."""
    n = stats["n"]
    deviation = stats["mean"] - (mu - stats["shift"])
    c = variance + n * prior_variance
    return (
        -n / 2 * (_LOG_2PI + torch.log(variance))
        - 0.5 * torch.log1p(n * prior_variance / variance)
        - stats["sum_sq"] / (2 * variance)
        - n * deviation**2 / (2 * c)
    )


def _poisson_statistics(x: torch.Tensor, segments: _Segments) -> dict:
    if bool((x < 0).any()) or bool((x != torch.round(x)).any()):
        raise ValueError("Poisson expects non-negative integer counts")
    return {
        "n": segments.length,
        "total": segments.sums(x),
        "log_factorials": segments.sums(torch.lgamma(x + 1)),
    }


def _poisson_marginal(stats: dict, alpha, beta) -> torch.Tensor:
    """Gamma-Poisson marginal likelihood (Gelman et al. 2013, section 2.6)."""
    total = stats["total"]
    n = stats["n"]
    # lgamma(alpha + S) - lgamma(alpha) + alpha log(beta)
    # - (alpha + S) log(beta + n), arranged as for the Student-t marginal.
    return (
        _log_gamma_ratio(alpha, total)
        - alpha * torch.log1p(n / beta)
        - total * torch.log(beta + n)
        - stats["log_factorials"]
    )


@dataclass(frozen=True)
class _Model:
    positive: tuple  # hyperparameters that must be > 0
    real: tuple  # unconstrained location hyperparameters
    statistics: Callable[[torch.Tensor, _Segments], dict]
    marginal: Callable[..., torch.Tensor]
    shape: tuple = ()  # Gamma shapes, bounded by max_shape when fitted

    @property
    def names(self) -> tuple:
        return self.positive + self.real


_MODELS = {
    online_likelihoods.StudentT: _Model(
        ("alpha", "beta", "kappa"),
        ("mu",),
        _gaussian_statistics,
        _student_t_marginal,
        ("alpha",),
    ),
    online_likelihoods.NormalKnownVariance: _Model(
        ("variance", "prior_variance"),
        ("mu",),
        _gaussian_statistics,
        _normal_known_variance_marginal,
    ),
    online_likelihoods.Poisson: _Model(
        ("alpha", "beta"), (), _poisson_statistics, _poisson_marginal, ("alpha",)
    ),
}


def _model(likelihood) -> _Model:
    try:
        return _MODELS[likelihood]
    except (KeyError, TypeError):
        supported = ", ".join(f"online_likelihoods.{c.__name__}" for c in _MODELS)
        raise TypeError(
            f"likelihood must be one of the classes {supported}, got "
            f"{likelihood!r} (pass the class, not an instance)"
        ) from None


def _defaults(likelihood) -> dict:
    """The class's own constructor defaults, so that evidence computed with
    no hyperparameters matches ``likelihood()``."""
    parameters = inspect.signature(likelihood).parameters
    return {name: parameters[name].default for name in _model(likelihood).names}


def _float64_device(device) -> torch.device:
    """The requested device, or the CPU where float64 is unavailable (MPS)."""
    device = get_device(device)
    return torch.device("cpu") if device.type == "mps" else device


def _prepare_data(data, device: torch.device) -> torch.Tensor:
    x = torch.as_tensor(data).detach().to(device=device, dtype=torch.float64)
    if x.dim() != 1 or x.shape[0] == 0:
        raise ValueError(
            "data must be a non-empty univariate series of shape [T], got "
            f"shape {tuple(x.shape)}"
        )
    if not bool(torch.isfinite(x).all()):
        raise ValueError("data must be finite (no NaN or inf)")
    return x


def _as_scalar(name: str, value, device: torch.device) -> torch.Tensor:
    value = torch.as_tensor(value, dtype=torch.float64, device=device)
    if value.dim() != 0:
        raise ValueError(f"{name} must be a scalar, got shape {tuple(value.shape)}")
    return value


def _log_evidence(
    segments: _Segments,
    stats: dict,
    model: _Model,
    params: dict,
    log_hazard: torch.Tensor,
    log_survival: torch.Tensor,
) -> torch.Tensor:
    """Forward recursion over the start of the last segment.

    With ``E[e] = log p(x_0 .. x_{e-1})`` and ``E[0] = 0``,

    ``E[e] = logsumexp_s (E[s] + log w(s, e) + log M(s, e))``,

    where ``M(s, e)`` is the marginal likelihood of ``data[s:e]`` and
    ``w(s, e)`` the prior probability that a segment starts at ``s`` and
    continues through ``e - 1``: a changepoint before ``s`` (hazard ``H``;
    none is needed at ``s = 0``, where Adams & MacKay start with run length
    0) and ``e - 1 - s`` continuations (``1 - H`` each). Each gap between
    two observations is a changepoint with probability ``H``, independently,
    which is the constant-hazard prior of the run-length recursion; so
    ``E[T]`` equals the sum of the run-length recursion's one-step
    predictive normalizers (Turner et al. 2009, eq. 3), with no truncation.
    """
    log_marginal = model.marginal(stats, **params)
    is_later_segment = segments.start > 0
    continuations = segments.length - 1
    log_prior = torch.where(is_later_segment, log_hazard, 0.0) + torch.where(
        continuations > 0, continuations * log_survival, 0.0
    )
    blocks = torch.split(log_marginal + log_prior, list(range(1, segments.T + 1)))
    E = log_marginal.new_zeros(1)
    for block in blocks:
        E = torch.cat([E, torch.logsumexp(E + block, dim=0, keepdim=True)])
    return E[-1]


def online_log_evidence(
    data,
    likelihood: type,
    lam: Number = 100.0,
    device: Optional[Union[str, torch.device]] = None,
    **hyperparameters: Number,
) -> torch.Tensor:
    """
    Log marginal likelihood of a series under the online (BOCPD) model.

    This is ``log p(x_1:T | theta)``, the sum of the one-step predictive
    log densities of Adams & MacKay's run-length recursion (Turner, Saatci
    & Rasmussen 2009, eq. 3), for a constant hazard ``1 / lam`` and one of
    the univariate conjugate likelihoods. It is computed exactly (no
    run-length pruning) in float64 and is differentiable with respect to
    ``lam`` and every hyperparameter passed as a tensor with
    ``requires_grad=True``.

    Parameters
    ----------
    data : array-like or torch.Tensor
        Univariate series, shape ``[T]``.
    likelihood : type
        The online likelihood class whose model to use:
        ``online_likelihoods.StudentT``, ``online_likelihoods.Poisson`` or
        ``online_likelihoods.NormalKnownVariance`` (the class, not an
        instance).
    lam : float or torch.Tensor, optional
        Expected run length of the constant hazard, as for
        ``constant_hazard``; at least 1 (default 100).
    device : str, torch.device, or None, optional
        Where to compute (default the CPU). MPS has no float64, so an MPS
        device computes on the CPU.
    **hyperparameters : float or torch.Tensor
        Prior hyperparameters, named as in the class's constructor
        (``alpha``, ``beta``, ``kappa``, ``mu`` for ``StudentT``). Any left
        out take the class's defaults.

    Returns
    -------
    torch.Tensor
        0-dim float64 tensor: the log evidence in nats.

    Raises
    ------
    TypeError
        If ``likelihood`` is not a supported class or a hyperparameter name
        is unknown.
    ValueError
        If the data are not a finite 1-D series (or, for ``Poisson``, not
        non-negative integers), ``lam`` is below 1 or NaN, or a
        hyperparameter is out of range.

    Examples
    --------
    >>> import torch
    >>> from bayesian_changepoint_detection import online_likelihoods
    >>> from bayesian_changepoint_detection.learning import online_log_evidence
    >>> _ = torch.manual_seed(0)
    >>> data = torch.cat([torch.randn(50), torch.randn(50) + 4])
    >>> alpha = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    >>> evidence = online_log_evidence(
    ...     data, online_likelihoods.StudentT, lam=50, alpha=alpha, beta=1.0
    ... )
    >>> evidence.backward()
    >>> alpha.grad is not None
    True

    Notes
    -----
    The value is defined for ``1 <= lam <= inf``; the gradient with respect
    to ``lam`` is not, at the ends (``lam = 1`` gives NaN).
    Time and memory are ``O(T^2)``, and autograd keeps the graph of every
    segment: see the documentation page on hyperparameter learning for
    measured costs. The marginal likelihoods are the closed forms of Murphy
    (2007), eq. 95 (``StudentT``) and section 2 (``NormalKnownVariance``),
    and Gelman et al. (2013), section 2.6 (``Poisson``); each equals the
    product of the one-step predictive densities the online likelihood
    classes evaluate.

    References
    ----------
    Turner, R., Saatci, Y., & Rasmussen, C. E. (2009). Adaptive sequential
    Bayesian change point detection. NIPS Workshop on Temporal Segmentation.
    """
    model = _model(likelihood)
    device = _float64_device(device)
    x = _prepare_data(data, device)
    params = _hyperparameters(likelihood, hyperparameters, device)
    lam = _as_scalar("lam", lam, device)
    if not bool(lam.detach() >= 1):
        raise ValueError(f"lam must be at least 1, got {lam.item()}")
    segments = _Segments.of(x.shape[0], device)
    return _log_evidence(
        segments,
        model.statistics(x, segments),
        model,
        params,
        -torch.log(lam),
        torch.log1p(-1 / lam),
    )


def _hyperparameters(likelihood, given: dict, device: torch.device) -> dict:
    """Validated hyperparameters as 0-dim float64 tensors, defaults filled
    in from the class."""
    model = _model(likelihood)
    unknown = set(given) - set(model.names)
    if unknown:
        raise TypeError(
            f"unknown hyperparameter(s) {sorted(unknown)} for "
            f"{likelihood.__name__}; expected some of {list(model.names)}"
        )
    params = {}
    for name, default in _defaults(likelihood).items():
        value = _as_scalar(name, given.get(name, default), device)
        plain = value.detach()
        if name in model.positive and not bool((plain > 0) & torch.isfinite(plain)):
            raise ValueError(f"{name} must be positive and finite, got {plain.item()}")
        if name in model.real and not bool(torch.isfinite(plain)):
            raise ValueError(f"{name} must be finite, got {plain.item()}")
        params[name] = value
    return params


@dataclass(frozen=True)
class OnlineFit:
    """
    Result of ``fit_online_hyperparameters``.

    Attributes
    ----------
    likelihood : type
        The online likelihood class that was fitted.
    lam : float
        Fitted expected run length, for ``constant_hazard``.
    hyperparameters : dict
        Fitted prior hyperparameters, named as the class's constructor
        arguments: ``likelihood(**hyperparameters)`` builds the model.
    log_evidence : float
        Log evidence at the fitted values (nats).
    initial_log_evidence : float
        Log evidence at the starting values.
    iterations : int
        L-BFGS iterations taken.
    converged : bool
        Whether L-BFGS stopped on its tolerances rather than on
        ``max_iter`` or on a non-finite evidence.
    """

    likelihood: type
    lam: float
    hyperparameters: dict
    log_evidence: float
    initial_log_evidence: float
    iterations: int
    converged: bool

    @property
    def hazard(self) -> Callable:
        """``partial(constant_hazard, lam)``, ready for the detectors."""
        return functools.partial(constant_hazard, self.lam)

    def make_likelihood(self, device=None) -> online_likelihoods.BaseLikelihood:
        """A fresh likelihood with the fitted hyperparameters (online
        likelihoods are single-use, so build one per detection run)."""
        return self.likelihood(**self.hyperparameters, device=device)


def fit_online_hyperparameters(
    data,
    likelihood: type,
    lam: float = 100.0,
    *,
    fixed: Iterable[str] = (),
    max_shape: float = 100.0,
    max_iter: int = 100,
    device: Optional[Union[str, torch.device]] = None,
    **initial: float,
) -> OnlineFit:
    """
    Fit the hazard and prior hyperparameters of the online model by
    maximizing its log evidence (Turner, Saatci & Rasmussen 2009).

    Maximizes ``online_log_evidence`` with L-BFGS, the gradients coming
    from autograd. The optimizer works on unconstrained values: ``lam = 1 +
    exp(u)`` keeps the hazard a probability, positive hyperparameters are
    ``exp(u)``, the shape ``alpha`` is ``exp(u)`` bounded smoothly by
    ``max_shape``, and ``mu`` is ``mean + std * u`` in units of the data.

    Parameters
    ----------
    data : array-like or torch.Tensor
        Univariate training series, shape ``[T]``.
    likelihood : type
        ``online_likelihoods.StudentT``, ``online_likelihoods.Poisson`` or
        ``online_likelihoods.NormalKnownVariance``.
    lam : float, optional
        Starting expected run length (default 100); above 1 and finite,
        or any value from 1 to ``inf`` if ``"lam"`` is in ``fixed``.
    fixed : iterable of str, optional
        Names to hold at their starting values, ``"lam"`` included; for
        example ``fixed=("variance",)`` when the noise level is known.
    max_shape : float, optional
        Upper bound on the fitted Gamma shape ``alpha`` of ``StudentT`` and
        ``Poisson`` (default 100). Without it the fit often drifts towards
        the known-variance (or known-rate) limit, ``alpha`` near 1e9 and
        beyond, where the evidence computed here stays exact but the
        float32 likelihood classes lose all accuracy: their log predictive
        is off by about 2e-5 nats per observation at ``alpha = 100``, 3e-4
        at 1 000 and 4e-2 at 1e5 (measured). At ``alpha = 100`` the Student
        t predictive has 200 degrees of freedom and is practically Normal,
        so the bound gives up little evidence. Raise it only if you use the
        values with float64 code of your own.
    max_iter : int, optional
        Maximum L-BFGS iterations (default 100).
    device : str, torch.device, or None, optional
        Where to compute (default the CPU); MPS falls back to the CPU.
    **initial : float
        Starting hyperparameters, named as in the class's constructor; the
        class's defaults otherwise.

    Returns
    -------
    OnlineFit
        Fitted ``lam`` and hyperparameters as floats, with the log evidence
        before and after. ``fit.make_likelihood()`` and ``fit.hazard`` plug
        into ``online_changepoint_detection``.

    Raises
    ------
    TypeError, ValueError
        As ``online_log_evidence``; also for an unknown name in ``fixed``,
        when nothing is left to fit, for a starting ``lam`` that is not
        above 1 and finite, or a starting ``alpha`` not below ``max_shape``.

    Examples
    --------
    >>> import torch
    >>> from bayesian_changepoint_detection import (
    ...     online_changepoint_detection, online_likelihoods,
    ... )
    >>> from bayesian_changepoint_detection.learning import (
    ...     fit_online_hyperparameters,
    ... )
    >>> _ = torch.manual_seed(0)
    >>> data = torch.cat([torch.randn(100), 3 + 0.5 * torch.randn(100)])
    >>> fit = fit_online_hyperparameters(data, online_likelihoods.StudentT)
    >>> fit.log_evidence >= fit.initial_log_evidence
    True
    >>> R, _ = online_changepoint_detection(data, fit.hazard, fit.make_likelihood())

    Notes
    -----
    The evidence is not concave in the hyperparameters, so L-BFGS finds a
    local maximum near the start. If the evidence or its gradient becomes
    non-finite during the search, the best finite point seen is returned
    with ``converged=False``. For the continuous models, data with exactly
    repeated values make the evidence unbounded (a segment of identical
    points has unbounded density as its prior variance goes to 0); the
    search can then head into that corner, with ``beta`` and ``kappa``
    falling by many orders of magnitude, and still report
    ``converged=True``. ``converged`` says only that L-BFGS stopped on its
    tolerances; check that the fitted values are sensible. A
    ``RuntimeWarning`` is issued when a fitted positive hyperparameter
    leaves ``[1e-15, 1e15]``, where the float32 classes can no longer run
    the fitted model.
    """
    model = _model(likelihood)
    device = _float64_device(device)
    x = _prepare_data(data, device)
    start = _hyperparameters(likelihood, initial, device)
    if isinstance(fixed, str):
        raise ValueError(
            f"fixed must be a collection of names, got the string {fixed!r}"
        )
    fixed = set(fixed)
    unknown = fixed - set(model.names) - {"lam"}
    if unknown:
        raise ValueError(f"unknown name(s) in fixed: {sorted(unknown)}")
    if "lam" in fixed:
        if not lam >= 1:
            raise ValueError(f"lam must be at least 1, got {lam}")
    elif not 1 < lam < math.inf:
        raise ValueError(f"the starting lam must be above 1 and finite, got {lam}")
    free = [name for name in ("lam",) + model.names if name not in fixed]
    if not free:
        raise ValueError("every parameter is fixed: nothing to fit")
    if isinstance(max_iter, bool) or not (
        isinstance(max_iter, numbers.Integral) and max_iter >= 1
    ):
        raise ValueError(f"max_iter must be a positive integer, got {max_iter}")
    max_iter = int(max_iter)
    if not 0 < max_shape < math.inf:
        raise ValueError(
            f"max_shape must be positive and finite, got {max_shape} (for a "
            "practically unbounded shape pass a large number such as 1e12)"
        )
    for name in model.shape:
        if name in free and not float(start[name]) < max_shape:
            raise ValueError(
                f"the starting {name} ({float(start[name])}) must be below "
                f"max_shape ({max_shape})"
            )
    log_max_shape = math.log(max_shape)

    # Unconstrained coordinates: each free value is a function of one
    # optimizer variable u, built so that u = 0 is a sensible scale.
    center = x.mean()
    spread = x.std() if x.shape[0] > 1 and bool(x.std() > 0) else x.new_tensor(1.0)

    def to_value(name, u):
        if name == "lam":
            return 1 + torch.exp(u)
        if name in model.shape:
            # log alpha = log max - softplus(log max - u): about u well below
            # the bound, and never above it.
            return torch.exp(
                log_max_shape - torch.nn.functional.softplus(log_max_shape - u)
            ).clamp(max=max_shape)  # exp(log(max)) can round one ulp above
        if name in model.positive:
            return torch.exp(u)
        return center + spread * u

    def to_u(name, value):
        if name == "lam":
            return math.log(value - 1)
        if name in model.shape:
            # Inverse of the above: softplus^-1(y) = log(expm1(y)).
            gap = log_max_shape - math.log(value)
            return log_max_shape - math.log(math.expm1(gap))
        if name in model.positive:
            return math.log(value)
        return float((value - center) / spread)

    plain = {"lam": float(lam), **{k: float(v) for k, v in start.items()}}
    u = {
        name: torch.tensor(
            to_u(name, plain[name]), dtype=torch.float64, device=device
        ).requires_grad_()
        for name in free
    }

    def value(name):
        if name in u:
            return to_value(name, u[name])
        return torch.tensor(plain[name], dtype=torch.float64, device=device)

    segments = _Segments.of(x.shape[0], device)
    stats = model.statistics(x, segments)

    def evidence():
        params = {name: value(name) for name in model.names}
        if "lam" in u:
            # lam = 1 + e^u: H = sigmoid(-u), so log H = -softplus(u) and
            # log(1 - H) = -softplus(-u), accurate in both tails.
            log_hazard = -torch.nn.functional.softplus(u["lam"])
            log_survival = -torch.nn.functional.softplus(-u["lam"])
        else:
            lam_value = torch.tensor(plain["lam"], dtype=torch.float64, device=device)
            log_hazard = -torch.log(lam_value)  # -inf for lam = inf
            log_survival = torch.log1p(-1 / lam_value)  # -inf for lam = 1
        return _log_evidence(segments, stats, model, params, log_hazard, log_survival)

    def snapshot():
        with torch.no_grad():
            return {name: float(value(name)) for name in plain}

    with torch.no_grad():
        initial_evidence = float(evidence())
    best = {"evidence": initial_evidence, "values": snapshot()}
    if not math.isfinite(initial_evidence):
        raise ValueError(
            f"the log evidence at the starting values is {initial_evidence}"
        )

    max_eval = 5 * max_iter
    optimizer = torch.optim.LBFGS(
        list(u.values()),
        lr=1.0,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        max_eval=max_eval,
    )
    # Minimize the negative evidence per observation, so the tolerances
    # mean the same thing for any T.
    scale = 1.0 / x.shape[0]
    diverged = False

    def closure():
        nonlocal diverged
        optimizer.zero_grad()
        loss = -evidence() * scale
        current = -loss.item() / scale
        if math.isfinite(current):
            loss.backward()
            if all(bool(torch.isfinite(v.grad)) for v in u.values()):
                if current > best["evidence"]:
                    best["evidence"] = current
                    best["values"] = snapshot()
                return loss
        # A non-finite loss or gradient: report an infinite loss with a zero
        # gradient, which makes L-BFGS stop; the best point is kept.
        diverged = True
        optimizer.zero_grad(set_to_none=False)
        return loss.detach().new_tensor(math.inf)

    optimizer.step(closure)
    # torch's LBFGS keeps its whole state under its first parameter.
    state = optimizer.state[u[free[0]]]
    iterations = state["n_iter"]
    hit_limit = iterations >= max_iter or state["func_evals"] >= max_eval
    values = best["values"]
    outside = [
        name
        for name in model.positive
        if not _FLOAT32_SAFE[0] <= values[name] <= _FLOAT32_SAFE[1]
    ]
    if outside:
        warnings.warn(
            f"fitted {', '.join(outside)} outside [{_FLOAT32_SAFE[0]:g}, "
            f"{_FLOAT32_SAFE[1]:g}]: the float32 likelihood classes cannot "
            "represent this model (values or their squares underflow or "
            "overflow), so a detector built from this fit would not run it. "
            "This usually means the data have exact ties; see the Notes.",
            RuntimeWarning,
            stacklevel=2,
        )
    return OnlineFit(
        likelihood=likelihood,
        lam=values["lam"],
        hyperparameters={name: values[name] for name in model.names},
        log_evidence=best["evidence"],
        initial_log_evidence=initial_evidence,
        iterations=iterations,
        converged=not (diverged or hit_limit),
    )
