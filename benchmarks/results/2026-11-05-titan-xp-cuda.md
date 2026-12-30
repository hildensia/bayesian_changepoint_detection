# CUDA against the CPU: NVIDIA TITAN Xp, Intel i7-8700

Measured on 2026-11-05 ([issue #43](https://github.com/hildensia/bayesian_changepoint_detection/issues/43)):

- **GPU:** NVIDIA TITAN Xp, 12 GB, Pascal (compute capability 6.1), driver
  580.
- **CPU:** Intel i7-8700, 6 cores, 12 threads.
- **Software:** Linux, Python 3.14, PyTorch 2.14.1+cu126 (CUDA 12.6), the
  library at commit `cd35b3b` (1.2.1 plus a CI-only change).
- **Protocol:** `benchmarks/_worker.py`, as
  [`benchmarks/README.md`](../README.md#protocol) describes. Each case is a
  new process with one warm-up call and up to five timed calls. The GPU is
  synchronized before the clock is read, and the median is reported.
- **Model:** `StudentT` in one dimension (d = 1) and `MultivariateT` in five
  (d = 5), for both detectors.
- **Threads:** The CPU ran each case with 1 and with 12 threads.

The detected changepoints (F1) were identical on every device at every size.

Times are in seconds. "CPU" is the faster of the 1-thread and 12-thread runs.
The last column divides it by the CUDA time, and **bold** marks a CUDA win.

## Offline (`offline_changepoint_detection`)

| T | d = 1: CPU | CUDA | CUDA vs CPU | d = 5: CPU | CUDA | CUDA vs CPU |
|---|---|---|---|---|---|---|
| 200 | 0.064 | 0.147 | 2.3x slower | 0.117 | 0.267 | 2.3x slower |
| 500 | 0.210 | 0.304 | 1.4x slower | 0.408 | 0.588 | 1.4x slower |
| 1 000 | 0.746 | 0.589 | **1.3x** | 1.296 | 1.202 | **1.1x** |
| 2 000 | 3.49 | 1.14 | **3.1x** | 4.40 | 2.34 | **1.9x** |
| 5 000 | 25.8 | 3.24 | **8.0x** | 25.6 | 6.24 | **4.1x** |
| 10 000 | 86.9 | 8.04 | **10.8x** | 86.9 | 14.3 | **6.1x** |

On CUDA, one call at d = 1 took 14.4 s at 15 000 points and 15.2 s at
16 000. At 17 000 points it ran out of GPU memory, as
[Memory](../../docs/devices.md#memory) explains. The CPU was not run beyond
10 000 points.

## Online (`online_changepoint_detection`)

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
replaced `torch.bmm` in online `MultivariateT` (#116). Before that change,
torch 2.14 sent the product to a Triton kernel, which needs a C compiler
and was a little slower. It took 29.4 s at 20 000 points, 3.8x faster than the
CPU.

## Streaming (`OnlineChangepointDetector`, d = 1, `max_run_length=1000`)

| T | CPU | CUDA | CUDA vs CPU |
|---|---|---|---|
| 2 000 | 0.70 | 1.74 | 2.5x slower |
| 10 000 | 3.58 | 9.54 | 2.7x slower |
| 50 000 | 17.5 | 46.2 | 2.6x slower |

## Threads

On the CPU, 12 threads made the online and streaming detectors slower than
1 thread at nearly every size. They cut offline time by about half or more from
5 000 points. For online runs on the CPU, try `torch.set_num_threads(1)`.
