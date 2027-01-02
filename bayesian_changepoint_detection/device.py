"""
Device management utilities for PyTorch tensors.

This module provides device selection (CPU by default, accelerators on request)
and tensor coercion.
"""

# The public path of these names. The code is in torch/device.py.
from ._public import publish
from .torch.device import (
    ensure_tensor,
    get_device,
    get_device_info,
    to_tensor,
)

__all__ = [
    "get_device",
    "to_tensor",
    "ensure_tensor",
    "get_device_info",
]

publish(globals())
