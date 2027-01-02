"""
Describe the segments between detected changepoints.

The detectors say *where* a series changes; ``segment_statistics`` says
*how*: the mean and spread of every segment, and for each changepoint the
direction and size of the change in mean (issue #42).
"""

# The public path of these names. The code is in torch/segments.py.
from ._public import publish
from .torch.segments import (
    SegmentStatistics,
    segment_statistics,
)

__all__ = [
    "SegmentStatistics",
    "segment_statistics",
]

publish(globals())
