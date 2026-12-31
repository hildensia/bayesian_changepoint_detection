# Installation

```bash
pip install bayesian-changepoint
```

The import name is `bayesian_changepoint_detection`. From 1.4.0, `import bcpd`
gives the same package. Both names share their modules, so an object pickled
under one name loads under the other. The examples write
`import bayesian_changepoint_detection as bcpd`, which also runs on 1.3.1 and
earlier.

You need Python 3.9 or later. `pip` installs PyTorch, 2.0 or later, and NumPy.
The example scripts and notebooks also need the `plot` extra:
`pip install "bayesian-changepoint[plot]"`.

## Install from source

After 1.3.1 the package has a compiled Rust module that runs `backend="rust"`.
From 1.4.0, PyPI has a wheel with the module for these platforms:

- Linux on x86-64 and ARM64, with glibc 2.17 or later
- macOS on ARM64
- Windows on x86-64

On another platform, `pip` builds the source distribution, and PyTorch must
have a wheel for that platform.

To build the package from a checkout or from the source distribution, install a
[Rust toolchain](https://rustup.rs), 1.85 or later. Then run:

```bash
pip install git+https://github.com/hildensia/bayesian_changepoint_detection.git
```

To work on the code, use the editable install of
[Contributing](contributing.md#development-setup). A plain `pip install .` does
not put the module in the source tree, which Python imports when you start it in
the checkout.

The module uses the stable ABI of CPython, so one build loads on CPython 3.9 and
later. A free-threaded CPython cannot load it.

## Use a CUDA GPU

Install the [PyTorch wheel that matches your card](https://pytorch.org/get-started/locally/)
before you install this library. The default wheel targets recent GPUs. Older
cards such as Pascal need the `cu126` index.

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
