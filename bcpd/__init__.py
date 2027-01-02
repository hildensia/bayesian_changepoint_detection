"""
Second import name of ``bayesian_changepoint_detection``, new in 1.4.0.

``import bcpd`` gives the package ``bayesian_changepoint_detection`` itself,
and ``bcpd.<submodule>`` is the same module object as
``bayesian_changepoint_detection.<submodule>``. A class therefore has one
identity under both names, and a pickle written under one name loads under
the other.

A type checker cannot follow the alias, so it reads the stubs next to this
file: ``__init__.pyi`` and one ``<submodule>.pyi`` per public submodule,
with the subpackage ``torch`` as the folder ``torch/``.
"""

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

import bayesian_changepoint_detection as _package

_ALIAS = __name__
_TARGET = _package.__name__


def _target_name(alias_name):
    return _TARGET + alias_name[len(_ALIAS) :]


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """
    Resolves ``bcpd.<submodule>`` to the module of the long name.

    Without it the import system would find the file of the submodule through
    the ``__path__`` of the package and execute it a second time, which gives
    a second set of classes.
    """

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_ALIAS + "."):
            return None
        target_spec = importlib.util.find_spec(_target_name(fullname))
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname,
            self,
            origin=target_spec.origin,
            is_package=target_spec.submodule_search_locations is not None,
        )

    def create_module(self, spec):
        module = importlib.import_module(_target_name(spec.name))
        # The import system is about to replace module.__spec__ with `spec`.
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module):
        module.__spec__ = module.__spec__.loader_state

    def get_code(self, fullname):
        """Lets ``python -m bcpd.<submodule>`` run the file of the long name."""
        target_name = _target_name(fullname)
        return importlib.util.find_spec(target_name).loader.get_code(target_name)


sys.meta_path.insert(0, _AliasFinder())
# The import system returns sys.modules["bcpd"] to the caller of `import bcpd`.
sys.modules[_ALIAS] = _package
