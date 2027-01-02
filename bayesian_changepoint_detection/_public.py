"""
The public paths of the objects that the ``torch`` subpackage defines.

A public module of the package, such as ``offline_likelihoods``, imports its
names from the module of the same name in ``torch``. ``publish`` makes the
public module the ``__module__`` of those classes and functions. A pickle
and a ``repr`` then name the path that callers import from, whatever file
holds the code.
"""


def publish(namespace: dict) -> None:
    """Sets ``__module__`` of every object in ``__all__`` of the module with
    the globals ``namespace`` to the name of that module."""
    for name in namespace["__all__"]:
        namespace[name].__module__ = namespace["__name__"]
