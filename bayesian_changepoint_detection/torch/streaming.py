"""
Streaming (incremental) online changepoint detection.

``online_changepoint_detection`` needs the whole series up front and returns
the ``[T + 1, T + 1]`` run-length matrix ``R``. ``OnlineChangepointDetector``
runs the same Adams & MacKay (2007) recursion one observation at a time and
keeps only the current column of ``R``, so it works on a stream of unknown
length (issue #13). With ``max_run_length`` set, memory and time per
observation are bounded as well.
"""

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import torch

from .._rust_backend import check_backend, rust_call
from ._rust_adapter import RustDetector, parse_model
from .bayesian_models import _log_run_length_update, _validate_data
from .device import ensure_tensor, get_device
from .online_likelihoods import BaseLikelihood as OnlineLikelihood


@dataclass
class _TorchState:
    """What the Torch recursion keeps between observations, with the
    attributes of ``RustDetector``."""

    log_posterior: torch.Tensor
    t: int = 0
    posterior: torch.Tensor = field(init=False)

    def __post_init__(self):
        self.posterior = torch.exp(self.log_posterior)

    @property
    def map_run_length(self) -> int:
        return int(torch.argmax(self.posterior))


class OnlineChangepointDetector:
    """
    Incremental Bayesian online changepoint detection (Adams & MacKay 2007).

    Feed observations one at a time with ``update``. After each one the
    detector holds the posterior over the current run length (the number of
    observations since the last changepoint), which is the column of ``R``
    that ``online_changepoint_detection`` would have produced at that step.

    Parameters
    ----------
    hazard_function : callable
        Maps a tensor of run lengths to hazard probabilities, e.g.
        ``partial(bcpd.constant_hazard, 250)``.
    likelihood_model : online_likelihoods.BaseLikelihood
        A fresh likelihood from ``online_likelihoods``. The Torch backend
        updates it in place, so do not share it with another detector or with
        ``online_changepoint_detection``. The Rust backend only reads it.
    max_run_length : int or None, optional
        If given, keep run lengths ``0 .. max_run_length`` only: after each
        update, longer run lengths are dropped and the posterior is
        renormalized, and the likelihood's parameters for them are pruned.
        Memory and time per observation are then O(``max_run_length``)
        instead of growing with the stream. The result is exact for the
        first ``max_run_length`` observations; after that it is the posterior
        given that no run length exceeded ``max_run_length``, which is a good
        approximation when segments are shorter than that. Default None:
        exact, and memory grows by one entry per observation.
    device : str, torch.device, or None, optional
        Device for the computation; defaults to the likelihood's device.
    backend : {"torch", "rust", "auto"}, optional
        ``"torch"`` (default), or ``"rust"`` (experimental) for the extension
        module ``_native``. ``"rust"`` supports the same models as in
        ``online_changepoint_detection``, and the Notes there list how the
        two backends differ. ``"auto"`` chooses Rust if the extension is
        installed and supports the model, and Torch otherwise. The choice
        is made once, when the detector is created, and the attribute
        ``backend`` holds it as ``"rust"`` or ``"torch"``. It does not
        depend on the hazard function, so a function that fails on the run
        lengths ``0 .. 1023`` raises on Rust where Torch runs a shorter
        stream. A detector on
        Rust reads the prior and ``partial(constant_hazard, lam)`` once,
        when it is created, so an invalid ``lam`` raises there and not at
        the first update. It calls
        any other hazard function on the run lengths ``0 .. 1023`` when it
        is created, and again on at least twice as many, always from 0,
        when the stream reaches the end of that table. With
        ``max_run_length`` the table ends there. A value outside ``[0, 1]``
        raises ``ValueError`` at the update that reads it, or at creation
        if it is within ``max_run_length`` and the first 1,024 run lengths. On Rust
        the detector cannot be pickled or deep-copied, and while one thread
        is in ``update`` or ``update_many``, any use of the detector from
        another thread raises ``RuntimeError``.

    Examples
    --------
    >>> from functools import partial
    >>> import bayesian_changepoint_detection as bcpd
    >>> detector = bcpd.OnlineChangepointDetector(
    ...     partial(bcpd.constant_hazard, 250),
    ...     bcpd.online_likelihoods.StudentT(),
    ...     max_run_length=500,
    ... )
    >>> for x in stream:
    ...     detector.update(x)
    ...     if detector.changepoint_probability(lag=10) > 0.5:
    ...         print("segment started at", detector.t - 10)

    Notes
    -----
    The recursion, per observation ``x_t`` with run-length posterior ``r``
    and predictive densities ``p(x_t | r)``:
    ``r'[k + 1] = r[k] p(x_t | k) (1 - H(k))`` and
    ``r'[0] = sum_k r[k] p(x_t | k) H(k)``, then ``r'`` is normalized.
    Adams & MacKay (2007), algorithm 1; the same arithmetic as
    ``online_changepoint_detection``, on log probabilities.
    """

    def __init__(
        self,
        hazard_function: Callable[[torch.Tensor], torch.Tensor],
        likelihood_model: OnlineLikelihood,
        max_run_length: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        *,
        backend: str = "torch",
    ):
        check_backend(backend)
        if max_run_length is not None:
            if isinstance(max_run_length, bool) or not isinstance(max_run_length, int):
                raise TypeError(
                    f"max_run_length must be an int or None, got {max_run_length!r}"
                )
            if max_run_length < 1:
                raise ValueError(
                    f"max_run_length must be at least 1, got {max_run_length}"
                )
            if not getattr(likelihood_model, "_run_length_state", ()):
                raise ValueError(
                    f"{type(likelihood_model).__name__} does not support "
                    "max_run_length: it declares no _run_length_state to prune"
                )
        if device is None and hasattr(likelihood_model, "device"):
            device = likelihood_model.device
        self.device = get_device(device)
        self.hazard_function = hazard_function
        self.likelihood_model = likelihood_model
        self.max_run_length = max_run_length
        self._state: Union[_TorchState, RustDetector]
        model = rust_call(
            backend, parse_model, hazard_function, likelihood_model, self.device
        )
        # The backend that runs the detector. "auto" is resolved here.
        self.backend = "torch" if model is None else "rust"
        if model is not None:
            self._state = RustDetector(model, max_run_length)
            return
        if hasattr(likelihood_model, "to"):
            likelihood_model.to(self.device)
        # Before any data the run length is 0 with probability 1 (R[:, 0]).
        self._state = _TorchState(
            torch.zeros(1, device=self.device, dtype=torch.float32)
        )

    def __setstate__(self, state):
        # Versions up to 1.3.1 pickled the recursion as `_posterior` and `_t`.
        if "_posterior" in state:
            state = dict(state, backend="torch")
            log_posterior = torch.log(state.pop("_posterior"))
            state["_state"] = _TorchState(log_posterior, state.pop("_t"))
        self.__dict__.update(state)

    @property
    def t(self) -> int:
        """Number of observations processed so far."""
        return self._state.t

    @property
    def run_length_posterior(self) -> torch.Tensor:
        """
        ``P(run length = r | observations so far)`` for ``r = 0, 1, ...``.

        A copy, of length ``t + 1`` (or ``max_run_length + 1`` once the bound
        is reached). Without a bound, equal to ``R[:t + 1, t]`` of
        ``online_changepoint_detection`` on the same data.
        """
        return self._state.posterior.clone()

    @property
    def map_run_length(self) -> int:
        """The most probable current run length (``argmax`` of the posterior)."""
        return self._state.map_run_length

    def changepoint_probability(self, lag: int) -> float:
        """
        Probability that a new segment started ``lag`` observations ago.

        That is ``P(run length = lag)``: the segment containing the latest
        observation began at data index ``t - lag``. This is entry
        ``t - lag`` of ``bcpd.changepoint_probabilities(R, lag)``, available as
        soon as observation ``t - 1`` has been processed. As with that function,
        ``lag = 0`` is uninformative under a constant hazard; use ``lag >= 1``.

        Raises
        ------
        ValueError
            If ``lag`` is negative, larger than ``t``, or beyond
            ``max_run_length``.
        """
        posterior = self._state.posterior
        if lag < 0 or lag >= posterior.numel():
            raise ValueError(
                f"lag must be in [0, {posterior.numel() - 1}] after "
                f"{self.t} observations, got {lag}"
            )
        return float(posterior[lag])

    def _as_observation(self, x) -> torch.Tensor:
        """``x`` as a real tensor of the shape the likelihood expects."""
        x = ensure_tensor(x, device=self.device)
        if x.is_complex():
            raise ValueError(f"observation must be real, got dtype {x.dtype}")
        dims = getattr(self.likelihood_model, "dims", None)
        if isinstance(dims, int) and not isinstance(dims, bool):
            if x.dim() == 0 and dims == 1:
                x = x.reshape(1)
            if tuple(x.shape) != (dims,):
                raise ValueError(
                    f"the likelihood expects observations of shape [{dims}], "
                    f"got {list(x.shape)}"
                )
        elif x.numel() != 1:
            raise ValueError(
                f"the likelihood expects scalar observations, got shape {list(x.shape)}"
            )
        return x

    def update(self, x) -> torch.Tensor:
        """
        Process one observation and return the new run-length posterior.

        Parameters
        ----------
        x : float, torch.Tensor or array-like
            A scalar for a univariate likelihood, a ``[dims]`` vector for a
            multivariate one. It is checked before the state changes: a
            rejected observation leaves the detector as it was.

        Returns
        -------
        torch.Tensor
            ``run_length_posterior`` after ``x`` (a copy).

        Raises
        ------
        ValueError
            If ``x`` has a wrong shape or is NaN or Inf, or if no run length
            that the detector keeps has a finite, positive probability after
            ``x``. A hazard value outside ``[0, 1]`` is not checked for, and
            raises where it makes a kept probability NaN. The detector is
            then as it was before the call.
        """
        if self.backend == "rust":
            # The extension checks that the values are finite. A float for a
            # scalar likelihood needs no other check, so it skips the tensor.
            scalar = not hasattr(self.likelihood_model, "dims")
            if not (scalar and isinstance(x, float)):
                x = self._as_observation(x)
            return self._state.update(x)
        x = self._as_observation(x)
        if not bool(torch.isfinite(x).all()):
            raise ValueError("observation is NaN or Inf; remove or impute it first")
        state = self._state
        n = state.log_posterior.numel()

        # `pdf` advances the likelihood: its counter and, at the first
        # observation, its origin. A rejection restores these attributes.
        likelihood_before = dict(vars(self.likelihood_model))
        pred_log_probs = self.likelihood_model.pdf(x)
        run_lengths = torch.arange(n, device=self.device, dtype=torch.float32)
        # A hazard built with its own `device=` may live elsewhere; follow r.
        # as_tensor also accepts a Python float or a NumPy array.
        H = torch.as_tensor(
            self.hazard_function(run_lengths), dtype=torch.float32, device=self.device
        )
        keep = None
        if self.max_run_length is not None and n + 1 > self.max_run_length + 1:
            keep = self.max_run_length + 1
        try:
            log_posterior = _log_run_length_update(
                state.log_posterior, pred_log_probs, H, state.t, keep
            )
        except ValueError:
            vars(self.likelihood_model).update(likelihood_before)
            raise

        self.likelihood_model.update_theta(x, t=state.t)
        if keep is not None:
            self.likelihood_model.prune(keep)
        self._state = _TorchState(log_posterior, state.t + 1)
        return self._state.posterior.clone()

    def update_many(self, data) -> torch.Tensor:
        """
        Process a series and return the MAP run length after each observation.

        The detector ends in the same state as after one ``update`` per
        observation. With ``backend="rust"`` the loop runs in the extension
        without the GIL. With ``backend="torch"`` it is a Python loop.

        Parameters
        ----------
        data : torch.Tensor or array-like
            Series of shape ``[T]``, or ``[T, dims]`` for a multivariate
            likelihood, with at least one observation.

        Returns
        -------
        torch.Tensor
            Shape ``[T]``, dtype ``long``. Entry ``i`` is ``map_run_length``
            after ``data[i]``.

        Raises
        ------
        ValueError
            If ``data`` has a wrong shape or a value that is NaN or Inf. This
            is checked first, and the detector stays as it was. Also if the
            model rejects one observation: ``Poisson`` a value that is not a
            count, and every model a value after which no run length has a
            positive probability. The detector then keeps the observations
            before that one, and ``t`` counts them.
        """
        data = _validate_data(
            ensure_tensor(data, device=self.device), self.likelihood_model
        )
        if self.backend == "rust":
            return self._state.update_many(data)
        self._as_observation(data[0])  # all rows have its shape
        map_run_lengths = []
        for x in data:
            self.update(x)
            map_run_lengths.append(self.map_run_length)
        return torch.tensor(map_run_lengths, dtype=torch.long, device=self.device)
