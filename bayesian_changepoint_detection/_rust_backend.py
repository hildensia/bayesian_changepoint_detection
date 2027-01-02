"""
The Rust backend of the detectors (experimental).

``backend="rust"`` runs a recursion in ``_native``, the extension module of
this package, built from ``libbcpd/python``. The extension takes numbers, not
callables, and knows the models listed here. ``parse_model`` (online) and
``parse_offline_model`` (offline) turn the likelihood, and online the hazard,
into those numbers, and reject what has no counterpart in Rust. A hazard that
is not ``partial(constant_hazard, lam)`` stays a callable, and
``_hazard_table`` evaluates it over the run lengths that the recursion reads.
``bayesian_models`` evaluates the prior function.

``rust_call`` decides which backend runs a call, for ``backend="rust"`` and
for ``backend="auto"``. The parse functions raise ``Unsupported`` for a call
that the extension cannot take. ``"rust"`` lets that error reach the caller
and ``"auto"`` runs Torch. Any other error is about invalid input, and
reaches the caller on both.
"""

import contextlib
import functools
import math
import sys
import threading
from typing import Callable, NamedTuple, Optional, TypeVar, Union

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

BACKENDS = ("torch", "rust", "auto")

Parsed = TypeVar("Parsed")


class Unsupported(ValueError):
    """A call that the extension cannot take: the likelihood, the shape of
    its parameters, the device or an argument has no counterpart in Rust.
    ``backend="rust"`` raises it and ``backend="auto"`` runs Torch."""


# Run lengths in the first table of hazards of a streaming detector. The
# table doubles when the stream reaches its end.
_HAZARD_BLOCK = 1024


class RustModel(NamedTuple):
    """The model the extension runs: a hazard and a likelihood, as the tuple
    of its name in the extension and its prior parameters. ``hazard`` is the
    float ``lam`` of ``constant_hazard(lam)``, or any other hazard function
    as the caller passed it. An observation has ``dims`` values."""

    hazard: Union[float, Callable]
    likelihood: tuple
    dims: int


def _floats(*parameters) -> tuple[float, ...]:
    """The prior parameters of a scalar likelihood as floats. Torch
    broadcasts a tensor or an array that holds a value per dimension, and
    the extension takes one value for every dimension."""
    for parameter in parameters:
        if math.prod(getattr(parameter, "shape", ())) != 1:
            raise Unsupported(
                "only one element tensors can be converted to Python scalars"
            )
    return tuple(map(float, parameters))


def _student_t(model: online_likelihoods.StudentT) -> tuple[tuple, int]:
    prior = (model.alpha0, model.beta0, model.kappa0, model.mu0)
    return ("student_t", *_floats(*prior)), 1


def _normal_known_variance(
    model: online_likelihoods.NormalKnownVariance,
) -> tuple[tuple, int]:
    prior = (model.variance, model.mu0, model.prior_variance)
    return ("normal_known_variance", *_floats(*prior)), 1


def _poisson(model: online_likelihoods.Poisson) -> tuple[tuple, int]:
    return ("poisson", *_floats(model.alpha0, model.beta0)), 1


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
    return ("student_t", *_floats(*prior))


def _offline_normal_known_variance(
    model: offline_likelihoods.NormalKnownVariance, data: torch.Tensor
) -> tuple:
    prior = (model.variance, model.mu0, model.prior_variance)
    return ("normal_known_variance", *_floats(*prior))


def _offline_poisson(model: offline_likelihoods.Poisson, data: torch.Tensor) -> tuple:
    return ("poisson", *_floats(model.alpha0, model.beta0))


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
        raise Unsupported(
            f"mu0 must hold {dims} values for data of shape {list(data.shape)}, "
            f"got shape {list(mu0.shape)}"
        )
    if psi0.shape != (dims, dims):
        raise Unsupported(
            f"Psi0 must have shape [{dims}, {dims}] for data of shape "
            f"{list(data.shape)}, got {list(psi0.shape)}"
        )
    # The extension reads the lower triangle, and Torch reads both. The
    # tolerance of an entry is relative to its two diagonal entries, so it
    # does not depend on the units of the other dimensions.
    diagonal = psi0.diagonal().abs()
    tolerance = _SYMMETRY * torch.sqrt(torch.outer(diagonal, diagonal))
    if not bool(((psi0 - psi0.T).abs() <= tolerance).all()):
        raise Unsupported('backend="rust" needs a finite and symmetric Psi0')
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


def rust_call(
    backend: str, parse: Callable[..., Parsed], *arguments
) -> Optional[Parsed]:
    """``parse(*arguments)`` if the extension runs the call, and None if
    Torch does.

    ``parse`` reads the arguments of the call and raises ``Unsupported`` for
    what the extension cannot take. ``"rust"`` raises that error, and raises
    ``ImportError`` later, from ``_load_extension``, if the extension is
    missing. ``"auto"`` returns None in both cases. ``backend`` has passed
    ``check_backend``.
    """
    if backend == "torch" or (backend == "auto" and _native is None):
        return None
    try:
        return parse(*arguments)
    except Unsupported:
        if backend == "rust":
            raise
        return None


def parse_model(
    hazard_function: Callable[[torch.Tensor], torch.Tensor],
    likelihood_model: online_likelihoods.BaseLikelihood,
    device: torch.device,
) -> RustModel:
    """The arguments of a detector as a ``RustModel``.

    Raises what ``parse_online_likelihood`` raises, and what the Torch
    recursion raises for a hazard that it cannot call. The extension checks
    the values of the numbers.
    """
    likelihood, dims = parse_online_likelihood(likelihood_model, device)
    return RustModel(_read_hazard(hazard_function), likelihood, dims)


def parse_online_likelihood(
    likelihood_model: online_likelihoods.BaseLikelihood, device: torch.device
) -> tuple[tuple, int]:
    """The likelihood of a detector as the tuple the extension takes, and
    the number of values of an observation.

    Raises ``Unsupported`` for a likelihood or a device that the extension
    does not support, and ``ValueError`` for a likelihood that has seen data,
    which no backend can run.
    """
    if device.type != "cpu":
        raise Unsupported(f'backend="rust" runs on the CPU only, got device {device}')
    kind = type(likelihood_model)
    if kind not in _ONLINE_LIKELIHOODS:
        supported = ", ".join(
            f"online_likelihoods.{model.__name__}" for model in _ONLINE_LIKELIHOODS
        )
        raise Unsupported(
            f'backend="rust" supports {supported}, got '
            f"{kind.__module__}.{kind.__qualname__}"
        )
    if _has_seen_observations(likelihood_model):
        raise ValueError(
            "the likelihood has already seen observations; create a new "
            f"{kind.__name__} for each run"
        )
    return _ONLINE_LIKELIHOODS[kind](likelihood_model)


def _has_seen_observations(likelihood_model: online_likelihoods.BaseLikelihood) -> bool:
    # `pdf` counts its calls in `t`, and `update_theta` adds one run length.
    return likelihood_model.t > 0 or any(
        len(getattr(likelihood_model, name)) > 1
        for name in likelihood_model._run_length_state
    )


def parse_offline_model(
    likelihood_model: offline_likelihoods.BaseLikelihood,
    device: torch.device,
    truncate: float = -math.inf,
) -> Callable[[torch.Tensor], tuple]:
    """The function that reads the likelihood of an offline function for
    validated data, as the tuple the extension takes. The data come second
    because the defaults of ``MultivariateT`` depend on their shape, and they
    are validated on ``device`` only once this has accepted it.

    Raises ``Unsupported`` for a finite ``truncate`` and for a likelihood or
    a device that the extension does not support. ``device`` is the one the
    caller asked for, before the fallback of MPS to the CPU. The returned
    function raises ``Unsupported`` for data or a prior parameter that
    require a gradient, for data without a value per observation and for prior parameters of a shape
    the likelihood does not take.
    The extension checks the values of the numbers.
    """
    if math.isfinite(truncate):
        raise Unsupported(
            'backend="rust" computes the exact sum; leave truncate at its '
            "default (-inf)"
        )
    if device.type != "cpu":
        raise Unsupported(f'backend="rust" runs on the CPU only, got device {device}')
    kind = type(likelihood_model)
    if kind not in _OFFLINE_LIKELIHOODS:
        supported = ", ".join(
            f"offline_likelihoods.{model.__name__}" for model in _OFFLINE_LIKELIHOODS
        )
        raise Unsupported(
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
        raise Unsupported(
            f"data must hold at least one value per observation, got shape "
            f"{list(data.shape)}"
        )
    parameters = vars(likelihood_model).values()
    if data.requires_grad or any(
        isinstance(value, torch.Tensor) and value.requires_grad for value in parameters
    ):
        raise Unsupported(
            'backend="rust" does not compute gradients; detach the data or use '
            'backend="torch"'
        )
    return read(likelihood_model, data)


def _read_hazard(hazard_function: Callable) -> Union[float, Callable]:
    """``lam`` of ``partial(bcpd.constant_hazard, lam)``, or ``hazard_function``
    itself.

    Only that partial can be read as a number. Evaluating another callable at
    some run lengths would not show that it is constant at the others, and a
    subclass of ``partial`` can compute anything. ``_hazard_table`` evaluates
    those.
    """
    if (
        type(hazard_function) is functools.partial
        and hazard_function.func is constant_hazard
    ):
        # The first call of the Torch recursion. It raises the same error for
        # a partial that cannot take a run length or has an invalid `lam`.
        hazard_function(torch.zeros(1))
        return float(hazard_function.args[0])
    if not callable(hazard_function):
        # What the first call of the Torch recursion raises.
        raise TypeError(
            f"{type(hazard_function).__name__!r} object is not callable: "
            "hazard_function must map run lengths to probabilities"
        )
    return hazard_function


def _hazard_table(hazard_function: Callable, start: int, stop: int):
    """The hazard at the run lengths ``start .. stop - 1``, as a float64
    NumPy vector of the float32 values that the Torch recursion would use.

    The call is the one of the Torch recursion before observation
    ``stop - 1``, on every run length from 0. Torch calls the function again
    before each observation, so the two backends agree only for a function
    whose value at a run length depends on nothing else.
    """
    run_lengths = torch.arange(stop, dtype=torch.float32, device="cpu")
    # as_tensor also accepts a Python float or a NumPy array, as in Torch.
    hazard = torch.as_tensor(
        hazard_function(run_lengths), dtype=torch.float32, device="cpu"
    ).detach()
    if hazard.dim() > 1 or hazard.numel() not in (1, stop):
        raise ValueError(
            "the hazard function must return one probability per run length, "
            f"got shape {list(hazard.shape)} for {stop} run lengths"
        )
    return hazard.expand(stop)[start:].to(torch.float64).contiguous().numpy()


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
        series, R.numpy(), _series_hazard(model, len(series)), model.likelihood
    )
    return R, torch.from_numpy(map_run_lengths)


def _series_hazard(model: RustModel, observations: int):
    """The hazard of ``model`` as the extension takes it for a whole series:
    ``lam``, or the table of the run lengths that the recursion reads."""
    if isinstance(model.hazard, float):
        return model.hazard
    # Observation t starts from the run lengths 0 .. t.
    return _hazard_table(model.hazard, 0, observations)


def viterbi_changepoints(
    data: torch.Tensor, model: RustModel
) -> tuple[torch.Tensor, torch.Tensor]:
    """The run lengths of the best path and its changepoints, as the Torch
    function returns them."""
    extension = _load_extension()
    series = _rows(data, model.dims)
    run_lengths, _ = extension.viterbi_changepoints(
        series, _series_hazard(model, len(series)), model.likelihood
    )
    path = torch.from_numpy(run_lengths)
    return path, torch.where(path[1:] == 0)[0] + 1


def _offline_rows(data: torch.Tensor):
    """Validated data of an offline function as a float64 NumPy array of
    shape ``[T, dims]``, which shares memory with ``data`` when that is
    float64."""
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
    ``OnlineChangepointDetector``.

    The extension holds a hazard that is not constant as a table. The table
    starts with ``_HAZARD_BLOCK`` run lengths and at least doubles when an
    update would read past its end, so a stream of ``n`` observations calls
    the hazard function about ``log2(n / _HAZARD_BLOCK)`` times. With
    ``max_run_length`` it stops at ``max_run_length + 1`` values.
    """

    def __init__(self, model: RustModel, max_run_length: Optional[int]):
        if max_run_length is not None:
            # A larger Python int does not fit the extension's argument, and
            # no stream reaches this bound.
            max_run_length = min(max_run_length, sys.maxsize)
        self._dims = model.dims
        # The run lengths that the posterior can hold, and the table covers.
        self._limit = None if max_run_length is None else max_run_length + 1
        self._covered = 0
        hazard = model.hazard
        self._hazard_function = None if isinstance(hazard, float) else hazard
        # Held from the growth of the table to the end of the update that
        # needs it. The extension rejects a second thread only while it runs.
        self._updating = threading.Lock()
        if self._hazard_function is not None:
            self._covered = self._bounded(_HAZARD_BLOCK)
            hazard = _hazard_table(self._hazard_function, 0, self._covered)
        self._detector = _load_extension().OnlineDetector(
            hazard, model.likelihood, max_run_length
        )

    def _bounded(self, run_lengths: int) -> int:
        return run_lengths if self._limit is None else min(run_lengths, self._limit)

    def _cover(self, observations: int) -> None:
        """Extends the table of hazards for that many more observations."""
        # An update from t observations starts from the run lengths 0 .. t.
        needed = self._bounded(self._detector.t + observations)
        if needed <= self._covered:
            return
        stop = self._bounded(max(needed, 2 * self._covered))
        self._detector.extend_hazard(
            _hazard_table(self._hazard_function, self._covered, stop)
        )
        self._covered = stop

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
        if self._hazard_function is None:
            return torch.from_numpy(self._detector.update(x))
        with self._covered_for(1):
            return torch.from_numpy(self._detector.update(x))

    def update_many(self, data: torch.Tensor) -> torch.Tensor:
        rows = _rows(data, self._dims)
        if self._hazard_function is None:
            return torch.from_numpy(self._detector.update_many(rows))
        with self._covered_for(len(rows)):
            return torch.from_numpy(self._detector.update_many(rows))

    @contextlib.contextmanager
    def _covered_for(self, observations: int):
        """The table of hazards extended for that many more observations,
        with other threads kept out until the update is done. Two threads
        that extended it at once would append the same values twice."""
        if not self._updating.acquire(blocking=False):
            raise RuntimeError("the detector is already in use by another thread")
        try:
            self._cover(observations)
            yield
        finally:
            self._updating.release()
