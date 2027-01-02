"""
Core Bayesian changepoint detection algorithms.

This module implements both online and offline Bayesian changepoint detection
algorithms using PyTorch for efficient computation and GPU acceleration.
"""

# The public path of these names. The code is in torch/bayesian_models.py.
from ._public import publish
from .torch.bayesian_models import (
    changepoint_probabilities,
    compute_run_length_posterior,
    get_map_changepoints,
    offline_changepoint_detection,
    offline_changepoint_marginals,
    online_changepoint_detection,
    resolve_backend,
    viterbi_changepoints,
)

__all__ = [
    "resolve_backend",
    "offline_changepoint_detection",
    "offline_changepoint_marginals",
    "online_changepoint_detection",
    "changepoint_probabilities",
    "get_map_changepoints",
    "compute_run_length_posterior",
    "viterbi_changepoints",
]

publish(globals())
