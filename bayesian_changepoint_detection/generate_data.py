"""
Data generation utilities for testing changepoint detection algorithms.

This module provides functions to generate synthetic time series data with
known changepoints for testing and benchmarking changepoint detection methods.
"""

# The public path of these names. The code is in torch/generate_data.py.
from ._public import publish
from .torch.generate_data import (
    generate_correlation_change_example,
    generate_mean_shift_example,
    generate_multinormal_time_series,
    generate_multivariate_normal_time_series,
    generate_normal_time_series,
    generate_variance_change_example,
    generate_xuan_motivating_example,
)

__all__ = [
    "generate_normal_time_series",
    "generate_multivariate_normal_time_series",
    "generate_correlation_change_example",
    "generate_mean_shift_example",
    "generate_variance_change_example",
    "generate_multinormal_time_series",
    "generate_xuan_motivating_example",
]

publish(globals())
