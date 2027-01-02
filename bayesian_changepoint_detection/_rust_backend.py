"""
The Rust backend of the detectors (experimental).

``backend="rust"`` runs a recursion in ``_native``, the extension module of
this package, built from ``libbcpd/python``. This module loads the extension
and does not import PyTorch. ``torch/_rust_adapter.py`` turns the arguments
of a call into the numbers that the extension takes.

``rust_call`` decides which backend runs a call, for ``backend="rust"`` and
for ``backend="auto"``. The parse functions raise ``Unsupported`` for a call
that the extension cannot take. ``"rust"`` lets that error reach the caller
and ``"auto"`` runs Torch. Any other error is about invalid input, and
reaches the caller on both.
"""

from typing import Callable, Optional, TypeVar

# Every wheel and every install from the sdist has the module. A checkout
# that was never built does not, and the Torch backend must still work there.
# `_load_extension` raises with the error as the cause.
_native_error = None
try:
    from . import _native
except ImportError as error:
    _native, _native_error = None, error

BACKENDS = ("torch", "rust", "auto")

Parsed = TypeVar("Parsed")


class Unsupported(ValueError):
    """A call that the extension cannot take: the likelihood, the shape of
    its parameters, the device or an argument has no counterpart in Rust.
    ``backend="rust"`` raises it and ``backend="auto"`` runs Torch."""


def check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")


def rust_call(
    backend: str, parse: Callable[..., Parsed], *arguments
) -> Optional[Parsed]:
    """``parse(*arguments)`` if the extension runs the call, and None if
    Torch does.

    ``parse`` reads the arguments of the call and raises ``Unsupported`` for
    what the extension cannot take. ``"rust"`` raises that error, and raises
    ``ImportError`` later, from ``_load_extension``, if the extension is
    missing. ``"auto"`` returns None in both cases. ``backend`` has passed
    ``check_backend``.
    """
    if backend == "torch" or (backend == "auto" and _native is None):
        return None
    try:
        return parse(*arguments)
    except Unsupported:
        if backend == "rust":
            raise
        return None


def _load_extension():
    if _native is None:
        raise ImportError(
            'backend="rust" needs the extension module '
            f"{__package__}._native, which this copy of the package could not "
            "import. An installed wheel has it. In a checkout of the "
            "repository, build it with a Rust toolchain: pip install -e ."
        ) from _native_error
    return _native
