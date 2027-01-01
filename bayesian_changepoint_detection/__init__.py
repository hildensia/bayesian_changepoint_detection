#!/usr/bin/env python3
"""
Bayesian Changepoint Detection Library.

A PyTorch-based library for Bayesian changepoint detection in time series data.
Implements both online and offline methods with GPU acceleration support.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

try:
    # Single source of truth is the workspace version in libbcpd/Cargo.toml,
    # which Maturin writes to the metadata of the distribution. The
    # argument is the *distribution* name, renamed from "bayescd" in 1.1.0;
    # the fallback keeps an older install readable.
    __version__ = _version("bayesian-changepoint")
except PackageNotFoundError:  # running from a source tree without an install
    try:
        __version__ = _version("bayescd")
    except PackageNotFoundError:
        __version__ = "unknown"

from . import generate_data, offline_likelihoods, online_likelihoods
from .bayesian_models import (
    changepoint_probabilities,
    compute_run_length_posterior,
    get_map_changepoints,
    offline_changepoint_detection,
    offline_changepoint_marginals,
    online_changepoint_detection,
    resolve_backend,
    viterbi_changepoints,
)
from .device import ensure_tensor, get_device, get_device_info, to_tensor
from .hazard_functions import constant_hazard, negative_binomial_hazard
from .online_likelihoods import MultivariateT, StudentT
from .priors import const_prior, geometric_prior, negative_binomial_prior
from .segments import SegmentStatistics, segment_statistics
from .streaming import OnlineChangepointDetector

__all__ = [
    "get_device",
    "to_tensor",
    "ensure_tensor",
    "get_device_info",
    "online_changepoint_detection",
    "offline_changepoint_detection",
    "offline_changepoint_marginals",
    "changepoint_probabilities",
    "get_map_changepoints",
    "compute_run_length_posterior",
    "viterbi_changepoints",
    "resolve_backend",
    "OnlineChangepointDetector",
    "segment_statistics",
    "SegmentStatistics",
    "constant_hazard",
    "negative_binomial_hazard",
    "const_prior",
    "geometric_prior",
    "negative_binomial_prior",
    "StudentT",
    "MultivariateT",
    "online_likelihoods",
    "offline_likelihoods",
    "generate_data",
]
