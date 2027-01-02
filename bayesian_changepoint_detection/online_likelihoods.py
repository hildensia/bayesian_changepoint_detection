"""
Online likelihood functions for Bayesian changepoint detection.

This module provides likelihood functions for online (sequential) changepoint detection
using PyTorch for efficient computation and GPU acceleration.
"""

# The public path of these names. The code is in torch/online_likelihoods.py.
from ._public import publish
from .torch.online_likelihoods import (
    BaseLikelihood,
    MultivariateT,
    NormalKnownVariance,
    Poisson,
    StudentT,
)

__all__ = [
    "BaseLikelihood",
    "StudentT",
    "MultivariateT",
    "Poisson",
    "NormalKnownVariance",
]

publish(globals())
