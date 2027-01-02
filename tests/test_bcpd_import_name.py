"""
Tests for ``bcpd``, the second import name of the package.
"""

import importlib
import pickle
import pkgutil
import subprocess
import sys
from importlib.machinery import PathFinder
from pathlib import Path

import pytest

import bayesian_changepoint_detection
import bcpd
import bcpd.offline_likelihoods
from bcpd import online_likelihoods
from bcpd.priors import const_prior

pytestmark = pytest.mark.behavior

LONG_NAME = "bayesian_changepoint_detection"
# The name of every submodule on disk, and whether it is a package.
IS_PACKAGE = {
    module.name[len(LONG_NAME) + 1 :]: module.ispkg
    for module in pkgutil.walk_packages(
        bayesian_changepoint_detection.__path__, LONG_NAME + "."
    )
}
SUBMODULES = sorted(IS_PACKAGE)
PUBLIC_SUBMODULES = [
    name
    for name in SUBMODULES
    if not any(part.startswith("_") for part in name.split("."))
]


def test_bcpd_is_the_package():
    assert bcpd is bayesian_changepoint_detection
    assert bcpd.__version__ == bayesian_changepoint_detection.__version__


def test_submodule_imports_give_the_same_objects():
    assert (
        bcpd.offline_likelihoods is bayesian_changepoint_detection.offline_likelihoods
    )
    assert online_likelihoods is bayesian_changepoint_detection.online_likelihoods
    assert const_prior is bayesian_changepoint_detection.const_prior


@pytest.mark.parametrize("submodule", SUBMODULES)
def test_every_submodule_on_disk_has_one_module_object(submodule):
    """Importing a submodule under ``bcpd`` must not execute its file again."""
    module = importlib.import_module(f"{LONG_NAME}.{submodule}")
    spec = module.__spec__
    assert importlib.import_module(f"bcpd.{submodule}") is module
    assert module.__spec__ is spec
    assert module.__name__ == f"{LONG_NAME}.{submodule}"


@pytest.mark.parametrize("submodule", PUBLIC_SUBMODULES)
def test_every_public_submodule_has_a_type_stub(submodule):
    """A type checker reads ``bcpd/<submodule>.pyi``, or
    ``bcpd/<submodule>/__init__.pyi`` for a package: the alias is dynamic."""
    # `bcpd` is the package itself, so ask for the file of the alias.
    alias = Path(PathFinder.find_spec("bcpd").origin).parent
    stub = alias.joinpath(*submodule.split("."))
    if IS_PACKAGE[submodule]:
        stub = stub / "__init__.pyi"
    else:
        stub = stub.with_suffix(".pyi")
    assert stub.read_text() == f"from {LONG_NAME}.{submodule} import *\n"


def test_missing_submodule_raises_under_the_bcpd_name():
    with pytest.raises(ModuleNotFoundError, match="bcpd.no_such_module"):
        importlib.import_module("bcpd.no_such_module")


@pytest.mark.parametrize("first", ["bcpd", LONG_NAME])
def test_import_order_and_warnings(first):
    """Either name can be imported first, and neither import warns."""
    second = LONG_NAME if first == "bcpd" else "bcpd"
    code = (
        f"import {first}.offline_likelihoods as a\n"
        f"import {second}.offline_likelihoods as b\n"
        f"import {first}, {second}\n"
        f"assert a is b and {first} is {second}\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", ["bcpd", LONG_NAME])
def test_python_m_runs_a_submodule_under_both_names(name):
    """``python -m bcpd.generate_data`` runs the file of the long name."""
    code = (
        "import runpy\n"
        f"namespace = runpy.run_module('{name}.generate_data', run_name='__main__')\n"
        "print(namespace['__file__'], namespace['__package__'], sep='\\n')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        bayesian_changepoint_detection.generate_data.__file__,
        name,
    ]
    result = subprocess.run(
        [sys.executable, "-m", f"{name}.generate_data"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_pickle_of_a_likelihood_loads_under_both_names():
    payload = pickle.dumps(bcpd.offline_likelihoods.StudentT(device="cpu"))
    # The pickle names the class by its long module name, so an install of
    # 1.3.1, which has no `bcpd`, loads it too.
    assert b"bayesian_changepoint_detection" in payload
    assert b"bcpd" not in payload
    loaded = pickle.loads(payload)
    assert type(loaded) is bcpd.offline_likelihoods.StudentT
    assert type(loaded) is bayesian_changepoint_detection.offline_likelihoods.StudentT
