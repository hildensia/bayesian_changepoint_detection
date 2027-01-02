"""
Streaming (incremental) online changepoint detection.

``online_changepoint_detection`` needs the whole series up front and returns
the ``[T + 1, T + 1]`` run-length matrix ``R``. ``OnlineChangepointDetector``
runs the same Adams & MacKay (2007) recursion one observation at a time and
keeps only the current column of ``R``, so it works on a stream of unknown
length (issue #13). With ``max_run_length`` set, memory and time per
observation are bounded as well.
"""

# The public path of these names. The code is in torch/streaming.py.
from ._public import publish
from .torch.streaming import OnlineChangepointDetector, _TorchState

__all__ = [
    "OnlineChangepointDetector",
]

publish(globals())
# A pickled detector holds a `_TorchState`, so its pickle names this module
# too.
_TorchState.__module__ = __name__
