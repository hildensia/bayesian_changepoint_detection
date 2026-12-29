# The Rust backend against Torch on an Intel i5-5257U

Through the public Python API, `backend="rust"` is 5 to 15 times as fast as
`backend="torch"`. Both backends detect the same changepoints in every timed
run. The limiter of the Rust backend is the arithmetic of the recursion, not the
calls between Python and Rust.

The claim before the measurement was a speedup of at least 10 on 1,000 online
points, 4 on 5,000 online points, 5 for streaming with `update`, and 8 for
streaming with `update_many`. All four hold.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Workload | Points | Torch | Rust | Speedup | 0.4 (NumPy) | F1 |
|---|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 323 ms (312 to 435) | 21.4 ms (21.2 to 21.6) | 15.0 (14.6 to 20.3) | 358 ms (348 to 431) | 1.00 |
| `online_changepoint_detection` | 5,000 | 2.50 s (2.46 to 2.65) | 0.472 s (0.471 to 0.481) | 5.3 (5.2 to 5.6) | 5.37 s (4.72 to 5.63) | 1.00 |
| Streaming, `update` | 10,000 | 4.04 s (3.95 to 4.18) | 0.407 s (0.405 to 0.413) | 9.9 (9.7 to 10.3) | | 0.92 |
| Streaming, `update` | 50,000 | 20.5 s (20.0 to 21.5) | 2.13 s (2.12 to 2.18) | 9.6 (9.5 to 10.1) | | 0.94 |
| Streaming, `update_many` | 10,000 | 4.00 s (3.92 to 4.11) | 0.342 s (0.339 to 0.359) | 11.7 (11.0 to 12.1) | | 0.92 |
| Streaming, `update_many` | 50,000 | 19.8 s (19.7 to 20.9) | 1.78 s (1.77 to 1.80) | 11.2 (11.1 to 11.8) | | 0.94 |

The table below has the latency of one `update` and one read of
`map_run_length`.

| Points | Backend | p50 | p95 | p99 |
|---|---|---|---|---|
| 10,000 | Torch | 400 µs (393 to 404) | 445 µs (432 to 519) | 541 µs (502 to 770) |
| 10,000 | Rust | 39.7 µs (39.5 to 39.9) | 49.4 µs (49.0 to 50.7) | 58.0 µs (53.0 to 65.5) |
| 50,000 | Torch | 396 µs (393 to 415) | 463 µs (442 to 498) | 726 µs (531 to 816) |
| 50,000 | Rust | 40.1 µs (39.8 to 40.4) | 49.6 µs (49.1 to 54.1) | 64.3 µs (57.1 to 71.6) |

The JSON file also has the slowest observation, about 45 ms on both backends at
50,000 points. It is the first one. The benchmark loops over a tensor, and
PyTorch splits the whole tensor before the first observation. The split alone
takes 37 ms.

## Memory and import

The peaks of the two backends are within 6 MiB of each other, except for
`update_many`.

| Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 252 MiB | 248 MiB | 4 MiB | 4 MiB |
| `online_changepoint_detection` | 5,000 | 343 MiB | 339 MiB | 95.4 MiB | 95.5 MiB |
| Streaming, `update` | 50,000 | 274 MiB | 268 MiB | 25 MiB | 25 MiB |
| Streaming, `update_many` | 50,000 | 272 MiB | 245 MiB | 23 MiB | 0 MiB |

The increase is over the memory of the process after its warm-up. At 5,000
points it is the matrix `R`, which has the same size on both backends. In
streaming, it is the split of the input tensor into 50,000 tensors.
`update_many` on Rust does not split it.

The package imports in 3.50 s (3.48 to 4.45) without the extension and in 3.61 s
(3.47 to 4.05) with it. The ranges overlap, and the import does not load the
extension. The first use of the extension adds 0.9 ms.

## Where the Rust time goes

Each line adds one layer to the line above. Medians of 7 runs in one process.

| Online | 1,000 points | 5,000 points |
|---|---|---|
| Kernel, no matrix | 18.4 ms | 402 ms |
| Kernel and matrix, memory already mapped | 19.5 ms | 434 ms |
| Public function, new memory for `R` | 19.9 ms | 481 ms |

| Streaming, per observation | `max_run_length=1` | 250 | 1,000 |
|---|---|---|---|
| Kernel (`update_many`) | 0.19 µs | 9.05 µs | 34.2 µs |
| One native call per observation | 0.43 µs | 9.38 µs | 34.5 µs |
| Python method, float input | 1.63 µs | 10.8 µs | 36.3 µs |
| Python method, tensor input | 4.25 µs | 13.6 µs | 39.6 µs |

The limiter is arithmetic on each run length, about 34 ns per run length and
observation. The slope between a bound of 250 and one of 1,000 gives that
number. At a bound of 1,000 the kernel is 86% of an `update` with a tensor. The
kernel is 92% of `online_changepoint_detection` on 1,000 points and 84% on 5,000
points.

A sampling profile of `update_many` puts about 55% of the samples in the C math
library, most of them in `log1pf`, `logf`, and `expf`. The kernel calls these
functions one value at a time. The other 43% is the code of the kernel. The profile ran while other
processes were active, so read its shares as approximate.

The floor of the Python API is the column for a bound of 1. An `update` costs at
least 4.3 µs with a tensor and 1.6 µs with a float. Conversion of the input
tensor is 2.6 µs of that. A faster kernel could therefore make an `update` at a
bound of 1,000 at most 9 times as fast as it is now. We did not try a kernel
that computes several values per instruction.

## Agreement

This is the largest difference of a posterior probability between the backends,
over every run length and every observation.

| Series | Torch to Rust | Torch to float64 | Rust to float64 |
|---|---|---|---|
| Online, 1,000 points | 1.1e-5 | 9.3e-6 | 3.8e-6 |
| Online, 5,000 points | 7.5e-5 | 7.9e-5 | 2.3e-5 |
| Streaming, 50,000 points | 1.6e-5 | | |

The MAP run length after each observation is identical. The float64 columns come
from a script that is not in the repository. It runs the recursion of Adams and
MacKay (2007) in NumPy with the log-gamma function of SciPy.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The commit is `v1.3.1-21-g4c0e6b4`. The extension is a release build.
- **Threads.** 1 on every side.
- **Precision.** The input is float64. The state is float32 on Torch and Rust, and
  float64 in version 0.4.
- **Model.** `StudentT(alpha=0.1, beta=0.1, kappa=1, mu=0)`. The hazard is
  `constant_hazard(n / 4)` online and `constant_hazard(250)` in streaming, with
  `max_run_length=1000`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Another project ran its tests on the machine during the session. A round counts
only if other processes used less than 0.3 cores during each of its runs. 25 more
rounds did not count for this reason. The JSON file keeps them under
`discarded`. It keeps an earlier complete run under `superseded`. That run
accepted up to 1.5 cores of other use. Its speedups are 16.0, 5.6, 9.9, 9.6,
11.5, and 11.4, in the order of the first table. For each workload and
size, every run in the file detects the same changepoints, version 0.4 included.
The file has 296 runs.

To repeat the measurements, build the extension as `rust/README.md` says. Then
run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --rounds 7
python benchmarks/rust_backend.py agreement
```
