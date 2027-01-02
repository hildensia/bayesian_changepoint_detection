"""
Offline likelihood functions for Bayesian changepoint detection.

This module provides likelihood functions for offline (batch) changepoint detection
using PyTorch for efficient computation and GPU acceleration.

All likelihoods expose two evaluation entry points:

- ``pdf(data, t, s)``: log marginal likelihood of the segment ``data[t:s]``
  (``s`` exclusive). Every likelihood must define it.
- ``pdf_rows(data, t)``: log marginal likelihoods of ``data[t:s]`` for every
  ``s`` in ``t+1 .. n`` in a single vectorized pass. The dynamic programming
  driver uses this method; it is the reason offline detection runs in seconds
  instead of minutes (see GitHub issue #47).

``setup()`` prepares the data once per dataset. The Normal models then take
the mean and the scatter of the segments with one start from cumulative sums
over that row, relative to its first observation (``_CumsumLikelihood``).
``Poisson`` takes its totals from prefix sums of the series.
"""

# The public path of these names. The code is in torch/offline_likelihoods.py.
from ._public import publish
from .torch.offline_likelihoods import (
    BaseLikelihood,
    FullCovarianceLikelihood,
    IndependentFeaturesLikelihood,
    MultivariateT,
    NormalKnownVariance,
    Poisson,
    StudentT,
)

__all__ = [
    "BaseLikelihood",
    "StudentT",
    "IndependentFeaturesLikelihood",
    "FullCovarianceLikelihood",
    "MultivariateT",
    "Poisson",
    "NormalKnownVariance",
]

publish(globals())
