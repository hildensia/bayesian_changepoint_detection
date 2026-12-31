# 📈 Bayesian changepoint detection (BCPD)

[![CI](https://github.com/hildensia/bayesian_changepoint_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/hildensia/bayesian_changepoint_detection/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/bayesian-changepoint.svg)](https://pypi.org/project/bayesian-changepoint/)
[![Docs](https://img.shields.io/badge/docs-online-blue.svg)](https://estcarisimo.github.io/bayesian_changepoint_detection/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/LICENSE)

<!-- --8<-- [start:intro] -->

Find the points where a time series changes regime. This library computes the
posterior probability of a change at each position, for univariate and
multivariate series. It runs on PyTorch and has no other dependency.

<!-- --8<-- [end:intro] -->

## ✨ Features

<!-- --8<-- [start:features] -->

- **Online detection** (Adams & MacKay 2007) updates its answer after every
  observation. Use it for streams.
- **Offline detection** (Fearnhead 2006) reads the whole series at once. Use it
  for a finished series, where it is usually more accurate.
- **Streaming** in bounded memory, one observation at a time.
- **Likelihoods** for real values, counts, and vectors.
- **CPU, CUDA, or Apple MPS** through one `device` argument.
- **Tested mathematics**: the closed forms are checked against `scipy` and
  against exhaustive enumeration.

<!-- --8<-- [end:features] -->

## 🚀 Quick start

<!-- --8<-- [start:quickstart] -->

```bash
pip install bayesian-changepoint
```

The import name is `bayesian_changepoint_detection`. The examples import it as
`bcpd`, after the acronym. From 1.4.0 you can also write `import bcpd`, which
gives the same package. You need Python 3.9 or later.

```python
from functools import partial

import torch

import bayesian_changepoint_detection as bcpd

# 150 points. The mean moves to 3 at index 50 and back to 0 at index 100.
torch.manual_seed(42)
data = torch.cat([torch.randn(50), torch.randn(50) + 3, torch.randn(50)])

# Online. The hazard says how often you expect a change: about every 250 points.
hazard = partial(bcpd.constant_hazard, 250)
likelihood = bcpd.online_likelihoods.StudentT()
R, _ = bcpd.online_changepoint_detection(data, hazard, likelihood)
print(bcpd.get_map_changepoints(R, min_separation=10))

# Offline. The prior is flat over segment lengths.
prior = partial(bcpd.const_prior, p=1 / (len(data) + 1))
likelihood = bcpd.offline_likelihoods.StudentT()
_, _, log_probs = bcpd.offline_changepoint_detection(data, prior, likelihood)
probs = torch.exp(log_probs).sum(0)  # probs[t] = P(a segment ends at t)
print(torch.where(probs > 0.5)[0])
```

The online detector prints `tensor([ 50, 100])`, the first point of each new
segment. The offline detector prints `tensor([49, 99])`, the last point of each
old one.

<!-- --8<-- [end:quickstart] -->

## 📖 Documentation

- [Installation](https://estcarisimo.github.io/bayesian_changepoint_detection/installation/) covers CUDA wheels, the `plot` extra, and
  replacing the older `bayescd` package.
- [Usage](https://estcarisimo.github.io/bayesian_changepoint_detection/usage/) covers both detectors, streaming, multivariate data, and the
  experimental Rust backend.
- [FAQ](https://estcarisimo.github.io/bayesian_changepoint_detection/faq/) explains how to choose a likelihood and tune it to your data.
- [Devices](https://estcarisimo.github.io/bayesian_changepoint_detection/devices/) says when a GPU helps and how much memory you need.
- [Performance](https://estcarisimo.github.io/bayesian_changepoint_detection/performance/) has timings and accuracy on real series.
- [API reference](https://estcarisimo.github.io/bayesian_changepoint_detection/api/detectors/) lists every function and class.
- [Changelog](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/CHANGELOG.md) records every release.

The [`examples/`](https://github.com/hildensia/bayesian_changepoint_detection/tree/master/examples)
folder has scripts and notebooks. They need the `plot` extra:
`pip install "bayesian-changepoint[plot]"`.

## 🤝 Contributing

Read [CONTRIBUTING.md](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/CONTRIBUTING.md)
for the development setup and the review process. Coding agents should also read
[AGENTS.md](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/AGENTS.md).
Report vulnerabilities as [SECURITY.md](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/SECURITY.md)
describes.

## 📝 Citation

<!-- --8<-- [start:citation] -->

If you use this library in your research, cite it together with the paper of the
detector you used, Adams & MacKay (2007) or Fearnhead (2006).

```bibtex
@software{bayesian_changepoint_detection,
  title   = {Bayesian Changepoint Detection: A PyTorch Implementation},
  author  = {Kulick, Johannes and Carisimo, Esteban},
  url     = {https://github.com/hildensia/bayesian_changepoint_detection},
  year    = {2026},
  version = {1.3.1}
}
```

<!-- --8<-- [end:citation] -->

## 🙏 Acknowledgements

Johannes Kulick wrote the original NumPy implementation and owns this
repository. Esteban Carisimo wrote the PyTorch version, packaged it for PyPI,
added the Rust backend, and maintains the library.

## 📄 License

[MIT](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/LICENSE).
