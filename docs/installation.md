# Installation

```bash
pip install bayesian-changepoint
```

With [uv](https://docs.astral.sh/uv/), run `uv add bayesian-changepoint`. The
import name is `bayesian_changepoint_detection`.

You need Python 3.9 or later and PyTorch 2.0 or later. `pip` installs PyTorch
for you. The example scripts and notebooks also need the `plot` extra:
`pip install "bayesian-changepoint[plot]"`.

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
