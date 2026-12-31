# Devices

Everything runs on the CPU by default. Use a GPU only for long series, and time
it first. On the hardware we measured:

- **Apple MPS** was slower than the CPU in every online run. The offline detector
  cannot use it and runs on the CPU instead.
- **CUDA** speeds up the offline detector from about 1,000 points. It speeds up
  the online detector from 2,000 to 5,000 points in five dimensions and from
  about 10,000 in one. It never helps the streaming detector.

## Choose a device

Name the device on the likelihood. The detector follows it.

```python
from functools import partial

import torch

import bayesian_changepoint_detection as bcpd

torch.manual_seed(0)
data = torch.cat([torch.randn(100), torch.randn(100) + 3])
hazard = partial(bcpd.constant_hazard, 100)

device = "cuda" if torch.cuda.is_available() else "cpu"
likelihood = bcpd.online_likelihoods.StudentT(device=device)
R, _ = bcpd.online_changepoint_detection(data, hazard, likelihood)

print(R.device)  # the same device as the likelihood
print(bcpd.get_map_changepoints(R).cpu())
```

- `device="auto"` picks the first available of CUDA, MPS, and the CPU.
- A `device` argument on the detector overrides the likelihood's device. The
  detector moves the data, the likelihood, and the output of the hazard there.
- The offline detector needs float64, which MPS does not have. If you select
  MPS, it warns and runs on the CPU.
- `backend="rust"` runs on the CPU only. It raises `ValueError` for another
  device.
- If CUDA fails with "no kernel image is available", install
  [the wheel for your card](installation.md#use-a-cuda-gpu).

## What we measured

### MPS

Online detector, Apple M-series laptop, PyTorch 2.14:

| Workload | CPU | MPS |
|---|---|---|
| `StudentT`, 1,000 points | 0.16 s | 2.5 s |
| `StudentT`, 5,000 points | 1.7 s | 11 s |
| `MultivariateT`, 10 dimensions, 1,000 points | 0.56 s | 17 s |

### CUDA

NVIDIA TITAN Xp against a six-core Intel i7-8700, PyTorch 2.14:

| Workload | CUDA is faster from | At the largest size measured |
|---|---|---|
| Offline, 1 dimension | 500 to 1,000 points | 10.8x faster at 10,000 |
| Offline, 5 dimensions | about 1,000 points | 6.1x faster at 10,000 |
| Online, 1 dimension | about 10,000 points | 1.7x faster at 20,000 |
| Online, 5 dimensions | 2,000 to 5,000 points | 4.2x faster at 20,000 |
| Streaming, `max_run_length=1000` | never | 2.6x slower at 50,000 |

The [full tables](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-11-05-titan-xp-cuda.md)
have every size and the protocol.

The GPU and the CPU both date from 2017. A newer GPU would probably win at
shorter lengths, but we have not measured one. If you have timings from other
hardware, open an issue with the GPU, the PyTorch version, the series length,
and the dimension.

On that CPU, the online detector was faster with one thread than with twelve at
nearly every size. Try `torch.set_num_threads(1)`.

## Time your own workload

Build a new likelihood for each run, discard the first run, and synchronize the
GPU before you read the clock.

```python
import time


def time_online(data, device, repeats=3):
    times = []
    for _ in range(repeats + 1):
        likelihood = bcpd.online_likelihoods.StudentT(device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        bcpd.online_changepoint_detection(data, hazard, likelihood)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return min(times[1:])


print(f"cpu: {time_online(data, 'cpu'):.3f} s")
if torch.cuda.is_available():
    print(f"cuda: {time_online(data, 'cuda'):.3f} s")
```

`examples/benchmark_offline.py` times the offline detector at several lengths, and
`examples/gpu_acceleration.py` compares the CPU with CUDA for the online one.

## Memory

The online and offline detectors keep tables that grow with the square of the
series length `T`, on every device. The streaming detector does not.

| Detector | Bytes | 10,000 points | 50,000 points |
|---|---|---|---|
| Online | `4 T²` | 0.4 GB | 10 GB |
| Offline, at its peak | `48 T²` | 4.8 GB | 120 GB |
| `offline_changepoint_marginals` | about `5 T²` up to 8,192 points (0.31 GB there), then proportional to `T` | under 0.1 GB | under 0.1 GB |
| Streaming with `max_run_length=K` | proportional to `K` | constant | constant |

On a 12 GB GPU, the offline detector ran 16,000 points and ran out of memory at
17,000. For a longer series, use
[`offline_changepoint_marginals`](usage.md#only-the-probability-at-each-position)
if the probability of a change at each position is enough, or
[`OnlineChangepointDetector`](usage.md#streaming). Do not split the series and run
the detector on each piece, because the prior restarts at every cut.
