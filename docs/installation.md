# Installation

```bash
pip install bayesian-changepoint
```

With [uv](https://docs.astral.sh/uv/), run `uv add bayesian-changepoint`. The
import name is `bayesian_changepoint_detection`.

From 1.4.0 you can also `import bcpd`. Both names give the same package, so
`bcpd.offline_likelihoods` and `bayesian_changepoint_detection.offline_likelihoods`
are one module, and an object pickled under one name loads under the other. The
examples of this site write `import bayesian_changepoint_detection as bcpd`,
which also runs on 1.3.1 and earlier.

You need Python 3.9 or later and PyTorch 2.0 or later. `pip` installs PyTorch
for you. The example scripts and notebooks also need the `plot` extra:
`pip install "bayesian-changepoint[plot]"`.

## Install from source

After 1.3.1 the package has a compiled module, written in Rust, that runs
`backend="rust"`. From 1.4.0, PyPI has a wheel with the module for Linux on
x86-64 and ARM64 with glibc 2.17 or later, macOS on ARM64, and Windows on
x86-64. On another platform, `pip` builds the source distribution. PyTorch
must have a wheel for that platform too.

To build the package from a checkout or from the source
distribution, install a [Rust toolchain](https://rustup.rs), 1.85 or later.
`pip` downloads [Maturin](https://www.maturin.rs), which compiles the module.

```bash
pip install git+https://github.com/hildensia/bayesian_changepoint_detection.git
```

To work on the code, use the editable install of
[Contributing](contributing.md#development-setup). A plain `pip install .` in a
checkout leaves the source tree without the module, and Python started in that
directory imports the source tree.

The module uses the stable ABI of CPython, so one build loads on CPython 3.9 and
later. A free-threaded CPython cannot load it.

## Use a CUDA GPU

Install the PyTorch wheel that matches your card before you install this
library. The [PyTorch install page](https://pytorch.org/get-started/locally/)
lists the wheels. The default wheel targets recent GPUs. Older cards such as
Pascal need the `cu126` index.

`torch.cuda.is_available()` can return `True` on a wheel that does not support
your card. The detectors then fail with "no kernel image is available for
execution on the device".

## Replace an older package

This project was published as `bayesian-changepoint-detection` (0.2.dev1) and
then as `bayescd` (0.4). Neither gets updates. If you have one of them, replace
it:

```bash
pip uninstall bayescd bayesian-changepoint-detection
pip install bayesian-changepoint
```

Version 1.1.0 changed the online API. The [changelog](changelog.md) lists every
breaking change.
