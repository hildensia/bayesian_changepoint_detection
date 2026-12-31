"""The ``backend`` values that tests of the detectors run with."""

from importlib.util import find_spec

import pytest

RUST_INSTALLED = find_spec("bayesian_changepoint_detection._native") is not None

needs_rust = pytest.mark.skipif(
    not RUST_INSTALLED,
    reason="needs the extension module, which `pip install -e .` builds",
)
