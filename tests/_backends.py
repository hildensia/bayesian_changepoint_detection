"""The ``backend`` values that tests of the online detectors run with."""

from importlib.util import find_spec

import pytest

RUST_INSTALLED = find_spec("bayesian_changepoint_rust") is not None

needs_rust = pytest.mark.skipif(
    not RUST_INSTALLED,
    reason="needs the extension module of the Rust backend (rust/README.md)",
)
