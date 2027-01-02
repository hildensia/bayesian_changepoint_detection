"""
Prior probability distributions for Bayesian changepoint detection.

This module provides various prior distributions for modeling the probability
of changepoints in time series data.
"""

# The public path of these names. The code is in torch/priors.py.
from ._public import publish
from .torch.priors import (
    const_prior,
    geometric_prior,
    negative_binomial_prior,
)

__all__ = [
    "const_prior",
    "geometric_prior",
    "negative_binomial_prior",
]

publish(globals())
