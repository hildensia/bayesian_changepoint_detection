"""
The Rust backend of the detectors (experimental).

``backend="rust"`` runs a recursion in ``_native``, the extension module of
this package, built from ``libbcpd/python``. The extension takes numbers, not
callables, and knows the models listed here. ``parse_model`` (online) and
``parse_offline_model`` (offline) turn the likelihood, and online the hazard,
into those numbers, and reject what has no counterpart in Rust.
``bayesian_models`` evaluates the prior function and rejects a finite
``truncate``.
"""

import functools
import sys
from typing import Callable, NamedTuple, Optional, Union

import torch

from . import offline_likelihoods, online_likelihoods
from .hazard_functions import constant_hazard

# Every wheel and every install from the sdist has the module. A checkout
# that was never built does not, and the Torch backend must still work there.
# `_load_extension` raises with the error as the cause.
_native_error = None
try:
    from . import _native
except ImportError as error:
    _native, _native_error = None, error

BACKENDS = ("torch", "rust")


class RustModel(NamedTuple):
    """The model the extension runs: ``lam`` of the constant hazard and a
    likelihood, as the tuple of its name in the extension and its prior
    parameters. An observation has ``dims`` values."""

    lam: float
    likelihood: tuple
    dims: int


def _student_t(model: online_likelihoods.StudentT) -> tuple[tuple, int]:
    prior = (model.alpha0, model.beta0, model.kappa0, model.mu0)
    return ("student_t", *map(float, prior)), 1


def _normal_known_variance(
    model: online_likelihoods.NormalKnownVariance,
) -> tuple[tuple, int]:
    prior = (model.variance, model.mu0, model.prior_variance)
    return ("normal_known_variance", *map(float, prior)), 1


def _poisson(model: online_likelihoods.Poisson) -> tuple[tuple, int]:
    return ("poisson", float(model.alpha0), float(model.beta0)), 1


def _multivariate_t(model: online_likelihoods.MultivariateT) -> tuple[tuple, int]:
    # The Torch recursion starts from these float32 values of the prior mean
    # and of the inverse scale matrix, so the extension gets the same ones.
    return (
        "multivariate_t",
        float(model.dof0),
        float(model.kappa0),
        model.mu0.cpu().double().flatten().tolist(),
        model.scale_inv0.cpu().double().flatten().tolist(),
    ), model.dims


# The online likelihoods of the extension. A subclass may compute anything,
# so only these exact types are read.
_ONLINE_LIKELIHOODS = {
    online_likelihoods.StudentT: _student_t,
    online_likelihoods.NormalKnownVariance: _normal_known_variance,
    online_likelihoods.Poisson: _poisson,
    online_likelihoods.MultivariateT: _multivariate_t,
}


def _offline_student_t(
    model: offline_likelihoods.StudentT, data: torch.Tensor
) -> tuple:
    prior = (model.alpha0, model.beta0, model.kappa0, model.mu0)
    return ("student_t", *map(float, prior))


def _offline_normal_known_variance(
    model: offline_likelihoods.NormalKnownVariance, data: torch.Tensor
) -> tuple:
    prior = (model.variance, model.mu0, model.prior_variance)
    return ("normal_known_variance", *map(float, prior))


def _offline_poisson(model: offline_likelihoods.Poisson, data: torch.Tensor) -> tuple:
    return ("poisson", float(model.alpha0), float(model.beta0))


def _offline_multivariate_t(
    model: offline_likelihoods.MultivariateT, data: torch.Tensor
) -> tuple:
    rows = data.reshape(len(data), -1).to(torch.float64)
    dims = rows.shape[1]
    # The defaults depend on the number of dimensions, and the class
    # resolves them.
    dof0, mu0, psi0 = model._resolved_params(rows)
    # Torch broadcasts both. A shape that it would broadcast to another model
    # is rejected here.
    if mu0.dim() > 1 or mu0.numel() not in (1, dims):
        raise ValueError(
            f"mu0 must hold {dims} values for data of shape {list(data.shape)}, "
            f"got shape {list(mu0.shape)}"
        )
    if psi0.shape != (dims, dims):
        raise ValueError(
            f"Psi0 must have shape [{dims}, {dims}] for data of shape "
            f"{list(data.shape)}, got {list(psi0.shape)}"
        )
    # The extension reads the lower triangle, and Torch reads both. The
    # tolerance of an entry is relative to its two diagonal entries, so it
    # does not depend on the units of the other dimensions.
    diagonal = psi0.diagonal().abs()
    tolerance = _SYMMETRY * torch.sqrt(torch.outer(diagonal, diagonal))
    if not bool(((psi0 - psi0.T).abs() <= tolerance).all()):
        raise ValueError('backend="rust" needs a finite and symmetric Psi0')
    return (
        "multivariate_t",
        float(dof0),
        float(model.kappa0),
        mu0.expand(dims).tolist(),
        psi0.flatten().tolist(),
    )


def _offline_independent_features(
    model: offline_likelihoods.IndependentFeaturesLikelihood, data: torch.Tensor
) -> tuple:
    return ("independent_features",)


def _offline_full_covariance(
    model: offline_likelihoods.FullCovarianceLikelihood, data: torch.Tensor
) -> tuple:
    return ("full_covariance",)


# The largest difference between two mirrored entries of Psi0 that passes
# for rounding, relative to the geometric mean of their two diagonal
# entries. A product computed in float32 is symmetric to about 1e-7.
_SYMMETRY = 1e-6

# The offline likelihoods of the extension, each with the function that
# reads its prior for validated data, as the tuple of its name in the
# extension and its prior parameters. A subclass may compute anything, so
# only these exact types are read.
_OFFLINE_LIKELIHOODS = {
    offline_likelihoods.StudentT: _offline_student_t,
    offline_likelihoods.MultivariateT: _offline_multivariate_t,
    offline_likelihoods.NormalKnownVariance: _offline_normal_known_variance,
    offline_likelihoods.Poisson: _offline_poisson,
    offline_likelihoods.IndependentFeaturesLikelihood: _offline_independent_features,
    offline_likelihoods.FullCovarianceLikelihood: _offline_full_covariance,
}


def check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")


def parse_model(
    hazard_function: Callable[[torch.Tensor], torch.Tensor],
    likelihood_model: online_likelihoods.BaseLikelihood,
    device: torch.device,
) -> RustModel:
    """The arguments of a detector as a ``RustModel``.

    Raises ``ValueError`` for a hazard, a likelihood or a device that the
    extension does not support, and for a likelihood that has seen data. The
    extension checks the values of the numbers.
    """
    if device.type != "cpu":
        raise ValueError(f'backend="rust" runs on the CPU only, got device {device}')
    kind = type(likelihood_model)
    if kind not in _ONLINE_LIKELIHOODS:
        supported = ", ".join(
            f"online_likelihoods.{model.__name__}" for model in _ONLINE_LIKELIHOODS
        )
        raise ValueError(
            f'backend="rust" supports {supported}, got '
            f"{kind.__module__}.{kind.__qualname__}"
        )
    if _has_seen_observations(likelihood_model):
        raise ValueError(
            "the likelihood has already seen observations; create a new "
            f"{kind.__name__} for each run"
        )
    likelihood, dims = _ONLINE_LIKELIHOODS[kind](likelihood_model)
    return RustModel(_constant_hazard_lam(hazard_function), likelihood, dims)


def _has_seen_observations(likelihood_model: online_likelihoods.BaseLikelihood) -> bool:
    # `pdf` counts its calls in `t`, and `update_theta` adds one run length.
    return likelihood_model.t > 0 or any(
        len(getattr(likelihood_model, name)) > 1
        for name in likelihood_model._run_length_state
    )


def parse_offline_model(
    likelihood_model: offline_likelihoods.BaseLikelihood, device: torch.device
) -> Callable[[torch.Tensor], tuple]:
    """The function that reads the likelihood of an offline function for
    validated data, as the tuple the extension takes. The data come second
    because the defaults of ``MultivariateT`` depend on their shape, and they
    are validated on ``device`` only once this has accepted it.

    Raises ``ValueError`` for a likelihood or a device that the extension
    does not support. ``device`` is the one the caller asked for, before the
    fallback of MPS to the CPU. The returned function raises ``ValueError``
    for data without a value per observation and for prior parameters of a
    shape the likelihood does not take.
    The extension checks the values of the numbers.
    """
    if device.type != "cpu":
        raise ValueError(f'backend="rust" runs on the CPU only, got device {device}')
    kind = type(likelihood_model)
    if kind not in _OFFLINE_LIKELIHOODS:
        supported = ", ".join(
            f"offline_likelihoods.{model.__name__}" for model in _OFFLINE_LIKELIHOODS
        )
        raise ValueError(
            f'backend="rust" supports {supported}, got '
            f"{kind.__module__}.{kind.__qualname__}"
        )
    return functools.partial(
        _read_offline_model, _OFFLINE_LIKELIHOODS[kind], likelihood_model
    )


def _read_offline_model(
    read: Callable[[offline_likelihoods.BaseLikelihood, torch.Tensor], tuple],
    likelihood_model: offline_likelihoods.BaseLikelihood,
    data: torch.Tensor,
) -> tuple:
    # Torch sums over the dimensions, and gives such data a log likelihood
    # of 0.
    if data.dim() == 2 and data.shape[1] == 0:
        raise ValueError(
            f"data must hold at least one value per observation, got shape "
            f"{list(data.shape)}"
        )
    return read(likelihood_model, data)


def _constant_hazard_lam(hazard_function: Callable) -> float:
    """``lam`` of ``partial(bcpd.constant_hazard, lam)``.

    Only a partial can be read this way. Evaluating an arbitrary callable at
    some run lengths would not show that it is constant at the others. A
    subclass of ``partial`` can compute anything, so it is rejected too.
    """
    if (
        type(hazard_function) is functools.partial
        and hazard_function.func is constant_hazard
    ):
        # The first call of the Torch recursion. It raises the same error for
        # a partial that cannot take a run length or has an invalid `lam`.
        hazard_function(torch.zeros(1))
        return float(hazard_function.args[0])
    raise ValueError(
        'backend="rust" supports one hazard, functools.partial(constant_hazard, '
        f"lam), got {hazard_function!r}"
    )


def _load_extension():
    if _native is None:
        raise ImportError(
            'backend="rust" needs the extension module '
            f"{__package__}._native, which this copy of the package could not "
            "import. An installed wheel has it. In a checkout of the "
            "repository, build it with a Rust toolchain: pip install -e ."
        ) from _native_error
    return _native


def _series(data: torch.Tensor):
    """Validated ``[T]`` or ``[T, 1]`` data as a float64 NumPy vector, which
    shares memory with ``data`` when that is contiguous float64."""
    if data.dim() == 2 and data.shape[1] != 1:
        raise ValueError(
            "the likelihood expects scalar observations, got data of shape "
            f"{list(data.shape)}"
        )
    return data.reshape(-1).to(torch.float64).numpy(force=True)


def _rows(data: torch.Tensor, dims: int):
    """Validated data of an online detector as a float64 NumPy array of
    shape ``[T, dims]``, which shares memory with ``data`` when that is
    float64."""
    if dims == 1:
        return _series(data).reshape(-1, 1)
    # `_validate_data` has checked the shape against the likelihood's `dims`.
    return data.to(torch.float64).numpy(force=True)


def online_changepoint_detection(
    data: torch.Tensor, model: RustModel
) -> tuple[torch.Tensor, torch.Tensor]:
    """``R`` and the MAP run lengths, as the Torch detector returns them."""
    extension = _load_extension()
    series = _rows(data, model.dims)
    side = len(series) + 1
    # Torch allocates R, so a series too long for memory raises the same
    # error on both backends. The extension writes every entry.
    R = torch.empty(side, side, dtype=torch.float32, device="cpu")
    map_run_lengths = extension.online_changepoint_detection(
        series, R.numpy(), model.lam, model.likelihood
    )
    return R, torch.from_numpy(map_run_lengths)


def _offline_rows(data: torch.Tensor):
    """Validated data of an offline function as a float64 NumPy array of
    shape ``[T, dims]``, which shares memory with ``data`` when that is
    float64."""
    if data.requires_grad:
        raise ValueError(
            'backend="rust" does not compute gradients; detach the data or use '
            'backend="torch"'
        )
    return data.reshape(len(data), -1).to(torch.float64).numpy(force=True)


def offline_changepoint_detection(
    data: torch.Tensor, log_prior: torch.Tensor, likelihood: tuple
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Q``, ``P`` and ``Pcp``, as the Torch function returns them.

    ``log_prior[l - 1]`` is the log prior mass of segment length ``l``, in
    float64. ``likelihood`` is what the function of ``parse_offline_model``
    returns for ``data``.
    """
    series = _offline_rows(data)
    extension = _load_extension()
    n = len(series)
    # Torch allocates the tables, so a series too long for them raises the
    # same error on both backends. The extension writes every entry, and
    # raises MemoryError if its own transition matrix does not fit.
    Q = torch.empty(n, dtype=torch.float64, device="cpu")
    P = torch.empty(n, n, dtype=torch.float64, device="cpu")
    Pcp = torch.empty(n - 1, n - 1, dtype=torch.float64, device="cpu")
    extension.offline_changepoint_detection(
        series, log_prior.numpy(), Q.numpy(), P.numpy(), Pcp.numpy(), likelihood
    )
    return Q, P, Pcp


def offline_changepoint_marginals(
    data: torch.Tensor, log_prior: torch.Tensor, likelihood: tuple
) -> torch.Tensor:
    """The log marginals, as the Torch function returns them."""
    series = _offline_rows(data)
    marginals = _load_extension().offline_changepoint_marginals(
        series, log_prior.numpy(), likelihood
    )
    return torch.from_numpy(marginals)


class RustDetector:
    """The recursion and its state in the extension, for
    ``OnlineChangepointDetector``."""

    def __init__(self, model: RustModel, max_run_length: Optional[int]):
        if max_run_length is not None:
            # A larger Python int does not fit the extension's argument, and
            # no stream reaches this bound.
            max_run_length = min(max_run_length, sys.maxsize)
        self._dims = model.dims
        self._detector = _load_extension().OnlineDetector(
            model.lam, model.likelihood, max_run_length
        )

    @property
    def t(self) -> int:
        return self._detector.t

    @property
    def posterior(self) -> torch.Tensor:
        return torch.from_numpy(self._detector.run_length_posterior())

    @property
    def map_run_length(self) -> int:
        return self._detector.map_run_length

    def update(self, x: Union[float, torch.Tensor]) -> torch.Tensor:
        """Processes ``x`` and returns the new posterior, a copy. ``x`` is a
        float, or a tensor of the shape the likelihood expects."""
        if isinstance(x, torch.Tensor):
            if self._dims == 1:
                x = x.item()
            else:
                x = x.to(torch.float64).numpy(force=True)
        return torch.from_numpy(self._detector.update(x))

    def update_many(self, data: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self._detector.update_many(_rows(data, self._dims)))
