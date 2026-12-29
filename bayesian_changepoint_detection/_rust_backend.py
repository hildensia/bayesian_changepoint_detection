"""
The Rust backend of the online detectors (experimental).

``backend="rust"`` runs the recursion in ``bayesian_changepoint_rust``, an
extension module built from ``rust/bcp-py``. The extension takes numbers, not
callables, and knows one model. ``parse_model`` is the only place that turns a
hazard callable and a likelihood object into those numbers, and it rejects
everything that has no counterpart in Rust.
"""

import functools
import importlib
import sys
from typing import Callable, NamedTuple, Optional

import torch

from . import online_likelihoods
from .hazard_functions import constant_hazard

BACKENDS = ("torch", "rust")
_EXTENSION = "bayesian_changepoint_rust"


class RustModel(NamedTuple):
    """The model the extension runs: ``constant_hazard(lam)`` and a
    univariate ``online_likelihoods.StudentT`` prior."""

    lam: float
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
    if type(likelihood_model) is not online_likelihoods.StudentT:
        kind = type(likelihood_model)
        raise ValueError(
            'backend="rust" supports one likelihood, online_likelihoods.StudentT, '
            f"got {kind.__module__}.{kind.__qualname__}"
        )
    if likelihood_model._shift_set:
        raise ValueError(
            "the likelihood has already seen observations; create a new StudentT "
            "for each run"
        )
    return RustModel(
        lam=_constant_hazard_lam(hazard_function),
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
            "StudentT expects scalar observations, got data of shape "
            f"{list(data.shape)}"
        )
    return data.reshape(-1).to(torch.float64).numpy(force=True)


def online_changepoint_detection(
    data: torch.Tensor, model: RustModel
) -> tuple[torch.Tensor, torch.Tensor]:
    """``R`` and the MAP run lengths, as the Torch detector returns them."""
    extension = _load_extension()
    series = _series(data)
    side = len(series) + 1
    # Torch allocates R, so a series too long for memory raises the same
    # error on both backends. The extension writes every entry.
    R = torch.empty(side, side, dtype=torch.float32, device="cpu")
    map_run_lengths = extension.online_changepoint_detection(series, R.numpy(), *model)
    return R, torch.from_numpy(map_run_lengths)


class RustDetector:
    """The recursion and its state in the extension, for
    ``OnlineChangepointDetector``."""

    def __init__(self, model: RustModel, max_run_length: Optional[int]):
        if max_run_length is not None:
            # A larger Python int does not fit the extension's argument, and
            # no stream reaches this bound.
            max_run_length = min(max_run_length, sys.maxsize)
        self._detector = _load_extension().OnlineDetector(*model, max_run_length)

    @property
    def t(self) -> int:
        return self._detector.t

    @property
    def posterior(self) -> torch.Tensor:
        return torch.from_numpy(self._detector.run_length_posterior())

    @property
    def map_run_length(self) -> int:
        return self._detector.map_run_length

    def update(self, x: float) -> torch.Tensor:
        """Processes ``x`` and returns the new posterior, a copy."""
        return torch.from_numpy(self._detector.update(x))

    def update_many(self, data: torch.Tensor) -> torch.Tensor:
        return torch.from_numpy(self._detector.update_many(_series(data)))
