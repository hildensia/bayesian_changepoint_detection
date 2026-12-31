# The online `NormalKnownVariance` and `Poisson` on the Rust backend, on an Intel i5-5257U

Through the public Python API, `backend="rust"` is 7 to 21 times as fast as
`backend="torch"` with `online_likelihoods.NormalKnownVariance` and 6 to 16
times with `online_likelihoods.Poisson`. Both backends detect the same
changepoints in every timed run. The limiter is the arithmetic per run length,
not the calls between Python and Rust.

The claims before the measurement were lower than the result in every row:

| Model | Workload | Claimed | Measured |
|---|---|---|---|
| `NormalKnownVariance` | Online, 1,000 points | 12 to 15 | 20.8 |
| `NormalKnownVariance` | Online, 5,000 points | about 5 | 7.4 |
| `NormalKnownVariance` | Streaming | 8 to 10 | 13.1 and 17.1 |
| `Poisson` | Online, 1,000 points | 8 to 12 | 15.8 |
| `Poisson` | Online, 5,000 points | about 4 | 5.9 |
| `Poisson` | Streaming | 6 to 9 | 10.1 and 12.5 |

The claims came from kernel times of 49 ns and 141 ns per run length and
observation, taken while other programs ran and before `Poisson` took the
product path for small counts. On a quiet machine the kernel takes 21 ns and
31 ns.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

`NormalKnownVariance`:

| Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 306 ms (299 to 323) | 14.7 ms (14.4 to 19.8) | 20.8 (15.2 to 22.4) | 0.75 |
| `online_changepoint_detection` | 5,000 | 2.37 s (2.32 to 2.43) | 0.319 s (0.318 to 0.327) | 7.4 (7.1 to 7.6) | 0.86 |
| Streaming, `update` | 10,000 | 3.66 s (3.58 to 3.73) | 0.277 s (0.275 to 0.283) | 13.1 (12.6 to 13.3) | 0.83 |
| Streaming, `update_many` | 10,000 | 3.60 s (3.57 to 3.70) | 0.209 s (0.209 to 0.227) | 17.1 (16.0 to 17.5) | 0.83 |

`Poisson`:

| Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 306 ms (301 to 338) | 19.3 ms (19.2 to 24.1) | 15.8 (12.7 to 17.6) | 1.00 |
| `online_changepoint_detection` | 5,000 | 2.71 s (2.67 to 2.76) | 0.457 s (0.455 to 0.465) | 5.9 (5.8 to 6.0) | 0.86 |
| Streaming, `update` | 10,000 | 3.85 s (3.77 to 3.93) | 0.380 s (0.373 to 0.382) | 10.1 (9.9 to 10.4) | 0.90 |
| Streaming, `update_many` | 10,000 | 3.82 s (3.72 to 4.05) | 0.307 s (0.305 to 0.317) | 12.5 (12.1 to 12.8) | 0.90 |

F1 is the same on both backends. It scores the detections against the
changes of the synthetic series, and says nothing about the speed.

The table below has the latency of one `update` and one read of
`map_run_length`.

| Model | Backend | p50 | p95 | p99 |
|---|---|---|---|---|
| `NormalKnownVariance` | Torch | 358 µs (352 to 367) | 407 µs (402 to 441) | 496 µs (471 to 593) |
| `NormalKnownVariance` | Rust | 26.2 µs (26.0 to 26.9) | 34.7 µs (33.7 to 35.2) | 42.1 µs (41.0 to 43.4) |
| `Poisson` | Torch | 380 µs (374 to 385) | 430 µs (420 to 520) | 514 µs (487 to 770) |
| `Poisson` | Rust | 37.9 µs (37.3 to 37.9) | 46.6 µs (45.5 to 47.4) | 57.8 µs (53.3 to 64.1) |

## Memory

The peak RSS and the increase are the same for the two models to within
1 MiB, so one table covers both.

| Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 252 MiB | 248 MiB | 3.9 MiB | 3.9 MiB |
| `online_changepoint_detection` | 5,000 | 343 MiB | 339 MiB | 95.5 MiB | 95.5 MiB |
| Streaming, `update` | 10,000 | 248 MiB | 242 MiB | 1.0 MiB | 0.6 to 0.8 MiB |
| Streaming, `update_many` | 10,000 | 248 MiB | 244 MiB | 0.8 MiB | 0 to 0.1 MiB |

The increase is over the memory of the process after its warm-up. The process
imports PyTorch on both sides, which is most of the peak. The JSON file has
the values per model.

## Where the Rust time goes

The kernel is the Rust function without Python. Per run length and
observation on 2,000 points, medians of 7 runs in one process:

| Model | Kernel |
|---|---|
| `StudentT` | 35.2 ns |
| `NormalKnownVariance` | 21.0 ns |
| `Poisson` | 31.3 ns |
| `Poisson`, counts all 0 | 18.4 ns |

On 2,000 points the kernel accounts for 42 ms of the 52.7 ms of the public
function with `NormalKnownVariance`, and for 63 ms of 68.7 ms with `Poisson`.
The rest is the result matrix and the call.

A count of 0 has a density with no logarithm of a product and no `lgamma`,
so 18 ns is the cost of the recursion alone and of a density that is one
multiplication. `NormalKnownVariance` is 3 ns above it. `Poisson` is 13 ns above
it, which is the logarithm of the rising product and the `lgamma` of the
count. So the limiter is the run-length recursion, the same code for every
model, and for `Poisson` the density as well. No sampling profiler was
installed, so the split inside the recursion is not measured.

The speedup falls between 1,000 and 5,000 points, as it does for `StudentT`
and `MultivariateT`. The cause was not measured here.

`StudentT` took 34 ns in the report of the same day for `MultivariateT`, so
the change to the detector in this branch, which subtracts the largest log
density before it adds the hazard, slowed the kernel by about 1 ns at most.

## Agreement

This is the largest difference of a posterior probability between the backends,
over every run length and every observation, on the timed series.

| Series | `NormalKnownVariance` | `Poisson` |
|---|---|---|
| Online, 1,000 points | 4.4e-6 | 7.9e-5 |
| Online, 5,000 points | 8.2e-6 | 8.2e-4 |
| Streaming, 10,000 points | 4.5e-6 | 4.3e-4 |

The MAP run length after each observation is identical. The difference for
`Poisson` is Torch's: it computes the density in float32 as a difference of two
`lgamma` terms that cancel, and Rust computes it in float64. On a stream of
counts with `max_run_length=300`, Rust is within 1.6e-5 of a float64 recursion
and Torch within 2.1e-4.

The same command on the other models, after the change to the detector, gives
9.5e-6 and 7.2e-5 for `StudentT` online and 1.5e-5 and 7.1e-5 for
`MultivariateT`, with identical MAP run lengths.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. Torch is `master` at `be9a391`, and the Rust side is this change on
  top of it, at `49941f2`. The extension is a release build.
- **Threads.** 1 on every side.
- **Precision.** The input is float64. The state is float32 on both backends.
- **Models.** `NormalKnownVariance(variance=1)` on the series of the `StudentT`
  workloads, and `Poisson()` on counts with rates of 4, 12, 2 and 8 per
  segment (`make_counts`), both with their default priors. The hazard is
  `constant_hazard(n / 4)` online and `constant_hazard(250)` in streaming, with
  `max_run_length=1000`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

A round counts only if other processes used less than 0.3 cores during each of
its runs. 101 more rounds did not count for this reason, 56 of them in the
first case while two other benchmarks ran on the machine. The JSON file keeps
them under `discarded`. The machine was also short of memory, with 11 GB in
swap, so loading a new process made the kernel work.

To repeat the measurements, build the extension as `rust/README.md` says. Then
run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads online_normal,update_normal,update_many_normal,online_poisson,update_poisson,update_many_poisson --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads online_normal,online_poisson
python benchmarks/rust_backend.py agreement --workloads online_normal,update_normal,online_poisson,update_poisson
```
