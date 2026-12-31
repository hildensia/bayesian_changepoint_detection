"""
The Rust backend of the detectors (experimental).

``backend="rust"`` runs a recursion in ``bayesian_changepoint_rust``, an
extension module built from ``rust/bcp-py``. The extension takes numbers, not
callables, and knows the models listed here. ``parse_model`` (online) and
``parse_offline_model`` (offline) are the only places that turn the arguments
of a detector into those numbers, and they reject everything that has no
counterpart in Rust.
"""

import functools
import importlib
import sys
from typing import Callable, NamedTuple, Optional, Union

import torch

from . import offline_likelihoods, online_likelihoods
from .hazard_functions import constant_hazard

BACKENDS = ("torch", "rust")
_EXTENSION = "bayesian_changepoint_rust"


class RustModel(NamedTuple):
    """The model the extension runs: ``constant_hazard(lam)`` and a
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


class OfflineRustModel(NamedTuple):
    """The prior of a univariate ``offline_likelihoods.StudentT``, in the
    order of the extension's arguments."""

    alpha: float
    beta: float
    kappa: float
    mu: float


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
) -> OfflineRustModel:
    """The likelihood of an offline function as an ``OfflineRustModel``.

    Raises ``ValueError`` for a likelihood or a device that the extension
    does not support. ``device`` is the one the caller asked for, before the
    fallback of MPS to the CPU. The extension checks the values of the
    numbers.
    """
    if device.type != "cpu":
        raise ValueError(f'backend="rust" runs on the CPU only, got device {device}')
    if type(likelihood_model) is not offline_likelihoods.StudentT:
        kind = type(likelihood_model)
        raise ValueError(
            'backend="rust" supports one likelihood, offline_likelihoods.StudentT, '
            f"got {kind.__module__}.{kind.__qualname__}"
        )
    return OfflineRustModel(
        alpha=float(likelihood_model.alpha0),
        beta=float(likelihood_model.beta0),
        kappa=float(likelihood_model.kappa0),
        mu=float(likelihood_model.mu0),
    )


def _constant_hazard_lam(hazard_function: Callable) -> float:
    """``lam`` of ``partial(constant_hazard, lam)``.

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
    # Not at the top of the module: the extension is optional, and importing
    # the package must work without it.
    try:
        return importlib.import_module(_EXTENSION)
    except ModuleNotFoundError as error:
        if error.name != _EXTENSION:
            raise
        raise ImportError(
            f'backend="rust" needs the extension module {_EXTENSION}, which is '
            "not installed and not on PyPI. Build it from a checkout of the "
            "repository, with a Rust toolchain: pip install ./rust/bcp-py"
        ) from error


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


def _offline_series(data: torch.Tensor):
    """Validated data of an offline function as a float64 NumPy vector."""
    if data.dim() == 2 and data.shape[1] != 1:
        raise ValueError(
            'backend="rust" supports univariate data, of shape [T] or [T, 1], '
            f"got shape {list(data.shape)}"
        )
    if data.requires_grad:
        raise ValueError(
            'backend="rust" does not compute gradients; detach the data or use '
            'backend="torch"'
        )
    return _series(data)


def offline_changepoint_detection(
    data: torch.Tensor, log_prior: torch.Tensor, model: OfflineRustModel
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Q``, ``P`` and ``Pcp``, as the Torch function returns them.

    ``log_prior[l - 1]`` is the log prior mass of segment length ``l``, in
    float64.
    """
    extension = _load_extension()
    series = _offline_series(data)
    n = len(series)
    # Torch allocates the tables, so a series too long for them raises the
    # same error on both backends. The extension writes every entry, and
    # raises MemoryError if its own transition matrix does not fit.
    Q = torch.empty(n, dtype=torch.float64, device="cpu")
    P = torch.empty(n, n, dtype=torch.float64, device="cpu")
    Pcp = torch.empty(n - 1, n - 1, dtype=torch.float64, device="cpu")
    extension.offline_changepoint_detection(
        series, log_prior.numpy(), Q.numpy(), P.numpy(), Pcp.numpy(), *model
    )
    return Q, P, Pcp


def offline_changepoint_marginals(
    data: torch.Tensor, log_prior: torch.Tensor, model: OfflineRustModel
) -> torch.Tensor:
    """The log marginals, as the Torch function returns them."""
    marginals = _load_extension().offline_changepoint_marginals(
        _offline_series(data), log_prior.numpy(), *model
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
