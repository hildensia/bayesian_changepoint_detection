"""
The public modules export the code of the ``torch`` subpackage.

A public module such as ``offline_likelihoods`` holds no code: it imports its
names from ``torch/offline_likelihoods.py``. These tests pin what callers
rely on: one object under both paths, the public path in ``__module__`` and
in a pickle, and PyTorch, not the subpackage, behind ``import torch``.
"""

import ast
import importlib
import pickle
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest
import torch

import bayesian_changepoint_detection as bcpd

pytestmark = pytest.mark.behavior

PUBLIC_MODULES = [
    "bayesian_models",
    "device",
    "generate_data",
    "hazard_functions",
    "offline_likelihoods",
    "online_likelihoods",
    "priors",
    "segments",
    "streaming",
]
PUBLIC_NAMES = [
    (module, name)
    for module in PUBLIC_MODULES
    for name in importlib.import_module(f"{bcpd.__name__}.{module}").__all__
]


def test_the_subpackage_is_not_pytorch():
    assert bcpd.torch.__name__ == f"{bcpd.__name__}.torch"
    assert bcpd.torch is not torch
    assert bcpd.torch.device.torch is torch


def test_no_module_outside_the_subpackage_imports_pytorch():
    package = Path(bcpd.__file__).parent
    subpackage = Path(bcpd.torch.__file__).parent
    importers = []
    for path in package.rglob("*.py"):
        if subpackage in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            if any(name.split(".")[0] == "torch" for name in names):
                importers.append(path.name)
    assert importers == []


def test_the_subpackage_holds_every_public_module():
    assert sorted(bcpd.torch.__all__) == PUBLIC_MODULES


@pytest.mark.parametrize("module, name", PUBLIC_NAMES)
def test_a_public_name_is_the_object_of_the_subpackage(module, name):
    public = importlib.import_module(f"{bcpd.__name__}.{module}")
    implementation = importlib.import_module(f"{bcpd.__name__}.torch.{module}")
    exported = getattr(public, name)
    assert exported is getattr(implementation, name)
    assert exported.__module__ == public.__name__


@pytest.mark.parametrize("module", PUBLIC_MODULES)
def test_a_public_module_exports_everything_its_code_defines(module):
    """A class or function that the public module does not export keeps the
    path of the subpackage in ``__module__``."""
    implementation = importlib.import_module(f"{bcpd.__name__}.torch.{module}")
    missing = [
        name
        for name, value in vars(implementation).items()
        if not name.startswith("_")
        and getattr(value, "__module__", None) == implementation.__name__
    ]
    assert missing == []


@pytest.mark.parametrize("module, name", PUBLIC_NAMES)
def test_a_pickle_names_the_public_path(module, name):
    exported = getattr(importlib.import_module(f"{bcpd.__name__}.{module}"), name)
    payload = pickle.dumps(exported)
    assert f"{bcpd.__name__}.{module}".encode() in payload
    assert b".torch" not in payload
    assert pickle.loads(payload) is exported


def test_pickles_of_instances_name_the_public_path():
    hazard = partial(bcpd.constant_hazard, 250)
    likelihood = bcpd.online_likelihoods.StudentT(device="cpu")
    statistics = bcpd.segment_statistics(torch.arange(6.0), [3])
    detector = bcpd.OnlineChangepointDetector(hazard, likelihood)
    detector.update(0.1)
    for value in (hazard, likelihood, statistics, detector):
        payload = pickle.dumps(value)
        assert b".torch" not in payload
        assert type(pickle.loads(payload)) is type(value)


def test_a_class_prints_its_public_path():
    assert repr(bcpd.offline_likelihoods.StudentT) == (
        "<class 'bayesian_changepoint_detection.offline_likelihoods.StudentT'>"
    )


@pytest.mark.parametrize(
    "first",
    [
        "bayesian_changepoint_detection.torch.streaming",
        "bayesian_changepoint_detection.torch",
        "bcpd.torch.offline_likelihoods",
    ],
)
def test_the_subpackage_can_be_imported_first(first):
    """The public paths are set whichever module a process imports first."""
    code = (
        f"import {first}\n"
        "import torch\n"
        "import bayesian_changepoint_detection as package\n"
        "assert torch.__name__ == 'torch' and hasattr(torch, 'Tensor')\n"
        "assert package.torch is not torch\n"
        "kind = package.torch.offline_likelihoods.StudentT\n"
        "assert kind is package.offline_likelihoods.StudentT\n"
        "assert kind.__module__ == package.offline_likelihoods.__name__\n"
    )
    result = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
