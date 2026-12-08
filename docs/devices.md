# Devices: CPU, CUDA and Apple MPS

Every likelihood and both detectors take a `device` argument, so the library
runs unchanged on the CPU, on a CUDA GPU or on Apple's MPS backend. This page
says what that argument does, what has been measured, and how to measure on
your own hardware. Every code block below is executed by the test suite
(`tests/test_docs_code_blocks.py`), on the CPU.

**Short version:** everything runs on the CPU unless you ask for an
accelerator, and you should ask only after timing it. On an Apple M-series
laptop the CPU beats MPS by 6–30x for the online detectors, and the offline
detector runs on the CPU whenever MPS is selected (see
[What has been measured](#what-has-been-measured)). On the one CUDA GPU
measured, an NVIDIA TITAN Xp, the offline detector beats the CPU from about
1 000 points (10.8x at 10 000), the online detector only from about 5 000
points in five dimensions and 10 000 in one, and the streaming detector
never (see [CUDA](#cuda)).

## How a device is chosen

`get_device(None)` returns the CPU, and every likelihood constructor calls
it, so a likelihood built without `device` lives on the CPU.
`get_device("auto")` picks the first available of CUDA, MPS, CPU. (Up to
1.1.0 the automatic choice was the default, which put every computation on
an accelerator that was usually slower.)

```python
from bayesian_changepoint_detection import get_device, get_device_info

print(get_device_info())  # cuda_available, mps_available, devices, ...
print(get_device())  # cpu: the default
print(get_device("auto"))  # the best available device on this machine
print(get_device("cpu"))  # an explicit choice is returned unchanged
```

Both detectors use the **likelihood's** device when their own `device`
argument is omitted, so choosing a device once, on the likelihood, is enough:

- `online_changepoint_detection(data, hazard, likelihood, device=None)`,
  `viterbi_changepoints` and `OnlineChangepointDetector`: when `device` is
  given, the likelihood's state, the data and the run-length matrix `R` are
  all moved to it, and the hazard's output is moved there at every step
  (so `partial(constant_hazard, 100, device="cpu")` with a CUDA likelihood
  works). Either way everything ends up on one device, so mixed CPU/GPU
  inputs cannot collide mid-recursion.
- `offline_changepoint_detection(data, prior, likelihood, device=None)`
  moves the data to that device and points the likelihood at it. The
  recursion runs in float64. **MPS has no float64**, so when MPS is
  selected the offline detector warns and runs on the CPU.

With the defaults, nothing leaves the CPU:

```python
from functools import partial

import torch

from bayesian_changepoint_detection import (
    const_prior,
    constant_hazard,
    get_map_changepoints,
    offline_changepoint_detection,
    online_changepoint_detection,
)
from bayesian_changepoint_detection.offline_likelihoods import StudentT as OfflineStudentT
from bayesian_changepoint_detection.online_likelihoods import StudentT

torch.manual_seed(0)
data = torch.cat([torch.randn(100), torch.randn(100) + 3])

R, map_run_lengths = online_changepoint_detection(
    data, partial(constant_hazard, 100), StudentT()
)
print("online, segment starts:", get_map_changepoints(R))
print("R lives on", R.device)

Q, P, changepoint_log_probs = offline_changepoint_detection(
    data, partial(const_prior, p=1 / 201), OfflineStudentT()
)
changepoint_probs = torch.exp(changepoint_log_probs).sum(0)
print("offline, P(change) > 0.5 at:", torch.where(changepoint_probs > 0.5)[0] + 1)
```

To opt into an accelerator, name it on the likelihood (or pass `"auto"`).
The code below stays correct on a machine without CUDA because it falls
back to the CPU.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

likelihood = StudentT(device=device)
R, map_run_lengths = online_changepoint_detection(data, partial(constant_hazard, 100), likelihood)
print("R lives on", R.device)  # same device as the likelihood

# Results move back to the CPU like any tensor.
starts = get_map_changepoints(R).cpu()
print(starts)
```

The MPS and CPU results are not bit-identical (both are float32, the
reductions differ in order); on the 200-point series above `R` agrees to
4e-6 and the segment starts are the same.

## What has been measured

The online recursion is a Python loop over the observations, and each step
works on tensors with at most `t + 1` entries. On an accelerator every step
pays a kernel-launch cost that dwarfs the arithmetic unless the per-step work
is large (high dimension, long series). The numbers in the README FAQ
(["Why is it slow on my laptop with a GPU?"](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/README.md#why-is-it-slow-on-my-laptop-with-a-gpu))
were taken on an Apple M-series laptop with PyTorch 2.14, CPU against MPS:
the CPU is 16x faster on 1 000 univariate points, 6x on 5 000, and 30x on
1 000 points in 10 dimensions. The offline detector never runs on MPS.

### CUDA

Measured on 2026-11-05 ([issue #43](https://github.com/hildensia/bayesian_changepoint_detection/issues/43)):

- **GPU:** NVIDIA TITAN Xp, 12 GB, Pascal (compute capability 6.1), driver
  580.
- **CPU:** Intel i7-8700, 6 cores, 12 threads.
- **Software:** Linux, Python 3.14, PyTorch 2.14.1+cu126 (CUDA 12.6), the
  library at commit `cd35b3b` (1.2.1 plus a CI-only change).
- **Protocol:** `benchmarks/_worker.py` as described in
  `benchmarks/README.md`: a fresh process per case, one warm-up call, up to
  five timed calls, the GPU synchronized before the clock is read, and the
  median reported. The likelihood is `StudentT` in one dimension (d = 1)
  and `MultivariateT` in five (d = 5), for both detectors. The CPU ran
  each case with 1 and with 12 threads. The
  detected changepoints (F1) were identical on every device at every size.

Times are in seconds. "CPU" is the faster of the 1-thread and 12-thread
runs, and the last column divides it by the CUDA time; **bold** marks a
CUDA win.

**Offline** (`offline_changepoint_detection`):

| T | d = 1: CPU | CUDA | CUDA vs CPU | d = 5: CPU | CUDA | CUDA vs CPU |
|---|---|---|---|---|---|---|
| 200 | 0.064 | 0.147 | 2.3x slower | 0.117 | 0.267 | 2.3x slower |
| 500 | 0.210 | 0.304 | 1.4x slower | 0.408 | 0.588 | 1.4x slower |
| 1 000 | 0.746 | 0.589 | **1.3x** | 1.296 | 1.202 | **1.1x** |
| 2 000 | 3.49 | 1.14 | **3.1x** | 4.40 | 2.34 | **1.9x** |
| 5 000 | 25.8 | 3.24 | **8.0x** | 25.6 | 6.24 | **4.1x** |
| 10 000 | 86.9 | 8.04 | **10.8x** | 86.9 | 14.3 | **6.1x** |

On CUDA, one call at d = 1 took 14.4 s at 15 000 points and 15.2 s at
16 000; 17 000 points ran out of GPU memory (see [Memory](#memory)). The CPU
was not run beyond 10 000 points.

**Online** (`online_changepoint_detection`):

| T | d = 1: CPU | CUDA | CUDA vs CPU | d = 5: CPU | CUDA | CUDA vs CPU |
|---|---|---|---|---|---|---|
| 200 | 0.058 | 0.164 | 2.8x slower | 0.082 | 0.200 | 2.4x slower |
| 500 | 0.144 | 0.375 | 2.6x slower | 0.250 | 0.523 | 2.1x slower |
| 1 000 | 0.318 | 0.780 | 2.5x slower | 0.675 | 0.996 | 1.5x slower |
| 2 000 | 0.762 | 1.55 | 2.0x slower | 1.79 | 2.10 | 1.2x slower |
| 5 000 | 2.71 | 4.01 | 1.5x slower | 7.96 | 5.36 | **1.5x** |
| 10 000 | 8.84 | 8.30 | **1.1x** | 29.8 | 11.5 | **2.6x** |
| 20 000 | 32.1 | 19.4 | **1.7x** | 113 | 26.8 | **4.2x** |

The d = 5 CUDA column was measured with the broadcast multiply that
replaced `torch.bmm` in online `MultivariateT` (#116). Before that change
torch 2.14 sent the product to a Triton kernel, which needs a C compiler
and was a little slower: 29.4 s at 20 000 points, 3.8x faster than the CPU.

**Streaming** (`OnlineChangepointDetector`, d = 1, `max_run_length=1000`):

| T | CPU | CUDA | CUDA vs CPU |
|---|---|---|---|
| 2 000 | 0.70 | 1.74 | 2.5x slower |
| 10 000 | 3.58 | 9.54 | 2.7x slower |
| 50 000 | 17.5 | 46.2 | 2.6x slower |

**Where CUDA starts to win:**

| Workload | CUDA wins from | Gain at the largest size measured |
|---|---|---|
| Offline, d = 1 | between 500 and 1 000 points | 10.8x at 10 000 |
| Offline, d = 5 | about 1 000 (clear from 2 000) | 6.1x at 10 000 |
| Online, d = 1 | about 10 000 (clear from 20 000) | 1.7x at 20 000 |
| Online, d = 5 | between 2 000 and 5 000 | 4.2x at 20 000 |
| Streaming | never: its tensors stay small | 2.6x slower at 50 000 |

Each offline step is a large table operation, which suits a GPU. The online
and streaming detectors pay a launch cost per observation, which only pays
off once the run-length vectors are long; with `max_run_length` they never
are.

**Threads:** on the CPU, 12 threads made the online and streaming
detectors *slower* than 1 thread at nearly every size, but cut offline time
by about half or more from 5 000 points. For online runs on the CPU, try
`torch.set_num_threads(1)`.

**Caveat:** this is one 2017 GPU against one 2017 six-core CPU, and the
numbers hold only for that pair. A newer GPU would probably move the
crossovers lower; none has been measured. Timings on other hardware are
welcome in a new issue, with the hardware, PyTorch version, dtype, series
length and dimension.

**Installing:** pick the PyTorch wheel index that matches the card
(<https://pytorch.org/get-started/locally/>). The default CUDA wheel targets
recent GPUs; on this Pascal card it had no kernels, yet
`torch.cuda.is_available()` returned `True` and both detectors then failed
with "no kernel image is available for execution on the device". The
`cu126` index works on Pascal.

## Measuring on your own hardware

`examples/gpu_acceleration.py` times the online detector on the CPU and, when
CUDA is available, on the GPU, and checks that the two agree.
`examples/benchmark_offline.py` times the offline detector at several
lengths. For a quick check of your own workload, time it like this. Three
details matter: GPU work is asynchronous, so synchronize before reading the
clock; the first run includes kernel compilation, so discard it; and an
online likelihood object accumulates state as it runs, so build a fresh one
for every run rather than reusing it.

```python
import time


def time_online(data, device, repeats=3):
    hazard = partial(constant_hazard, 250)
    times = []
    for _ in range(repeats + 1):
        likelihood = StudentT(device=device)  # single-use: one per run
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        online_changepoint_detection(data, hazard, likelihood, device=device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return min(times[1:])  # drop the warm-up run


torch.manual_seed(0)
series = torch.cat([torch.randn(150), torch.randn(150) + 3])
print(f"cpu: {time_online(series, 'cpu'):.3f} s")
if torch.cuda.is_available():
    print(f"cuda: {time_online(series, 'cuda'):.3f} s")
```

## Memory

Both detectors keep a `T x T` table, so memory grows with the square of the
series length whatever the device:

- online: `R` is `(T + 1) x (T + 1)` float32, 4 bytes per entry;
- offline: `P` is `T x T` and the changepoint table `(T - 1) x (T - 1)`,
  both float64, 8 bytes per entry, 16 bytes per `T²` together. Building
  the changepoint table allocates temporaries on top of that: the measured
  peak is **48 bytes per `T²`**, on the CPU and on CUDA alike (1.12 GiB at
  5 000 points, 4.47 GiB at 10 000, 11.44 GiB at 16 000).

```python
for T in (1_000, 10_000, 50_000):
    online_bytes = 4 * (T + 1) ** 2
    offline_bytes = 8 * T**2 + 8 * (T - 1) ** 2
    offline_peak = 48 * T**2
    print(
        f"T={T:>6}: online R {online_bytes / 1e9:6.2f} GB, "
        f"offline tables {offline_bytes / 1e9:6.2f} GB, offline peak {offline_peak / 1e9:6.2f} GB"
    )
```

A 10 000-point series needs 0.4 GB for `R`, and the offline detector needs
1.6 GB for its tables and 4.8 GB at peak; at 50 000 points the online
detector alone needs 10 GB. On the 12 GB TITAN Xp the largest offline
series that fit was 16 000 points; 17 000 raised `torch.OutOfMemoryError`,
and only after about 9 s of work, because the tables are allocated late in
the recursion. There is no built-in
chunking: splitting a series and running the detector on each piece changes
the model (the prior restarts at every chunk boundary), so it is not a
transparent memory optimization. For long series use
`OnlineChangepointDetector` instead of `online_changepoint_detection`: it
keeps one column of `R` rather than the whole matrix, and with
`max_run_length=K` its memory is O(K) whatever the length of the stream
(see "Streaming" in the README).
