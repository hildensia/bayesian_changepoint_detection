"""
Hazard functions for Bayesian changepoint detection.

Hazard functions specify the prior probability of a changepoint occurring
at each time step, given the run length (time since last changepoint).
"""

# The public path of these names. The code is in torch/hazard_functions.py.
from ._public import publish
from .torch.hazard_functions import (
    constant_hazard,
    negative_binomial_hazard,
)

__all__ = [
    "constant_hazard",
    "negative_binomial_hazard",
]

publish(globals())
