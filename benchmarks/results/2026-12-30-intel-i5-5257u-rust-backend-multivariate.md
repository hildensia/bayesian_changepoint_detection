# The online `MultivariateT` on the Rust backend, on an Intel i5-5257U

Through the public Python API, `backend="rust"` with
`online_likelihoods.MultivariateT` on 5 dimensions is 6 to 11 times as fast as
`backend="torch"`. Both backends detect the same changepoints in every timed
run. The limiter is the arithmetic of the rank-one update of each run length,
not the calls between Python and Rust.

The claim before the measurement was a speedup of 8 to 12 on 1,000 online
points, from an estimate of 150 ns per run length and observation. The
measured speedup is 11.0, at 138 ns.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 824 ms (814 to 889) | 75.2 ms (73.3 to 81.2) | 11.0 (10.0 to 11.5) | 1.00 |
| `online_changepoint_detection` | 5,000 | 10.9 s (10.6 to 11.3) | 1.75 s (1.75 to 1.80) | 6.2 (6.1 to 6.4) | 1.00 |
| Streaming, `update` | 10,000 | 12.1 s (11.7 to 12.5) | 1.49 s (1.47 to 1.54) | 8.1 (7.8 to 8.5) | 0.93 |
| Streaming, `update_many` | 10,000 | 12.2 s (11.9 to 12.6) | 1.32 s (1.32 to 1.35) | 9.2 (9.0 to 9.5) | 0.93 |

The table below has the latency of one `update` and one read of
`map_run_length`.

| Backend | p50 | p95 | p99 |
|---|---|---|---|
| Torch | 1.21 ms (1.18 to 1.22) | 1.33 ms (1.30 to 1.66) | 1.60 ms (1.47 to 2.40) |
| Rust | 150 µs (149 to 151) | 168 µs (166 to 198) | 206 µs (183 to 232) |

## Memory

| Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 256 MiB | 251 MiB | 3.9 MiB | 3.9 MiB |
| `online_changepoint_detection` | 5,000 | 347 MiB | 343 MiB | 95.5 MiB | 95.5 MiB |
| Streaming, `update` | 10,000 | 253 MiB | 248 MiB | 1.3 MiB | 0.8 MiB |
| Streaming, `update_many` | 10,000 | 253 MiB | 248 MiB | 0.8 MiB | 0 MiB |

The increase is over the memory of the process after its warm-up. The process
imports PyTorch on both sides, which is most of the peak.

## Where the Rust time goes

The kernel is the Rust function without Python. On 2,000 points of 5
dimensions it takes 275 ms, and the public function takes 278 ms. Per run
length and observation, medians of 7 runs in one process:

| Model | Dimensions | Kernel |
|---|---|---|
| `StudentT` | 1 | 34 ns |
| `MultivariateT` | 1 | 52 ns |
| `MultivariateT` | 2 | 70 ns |
| `MultivariateT` | 5 | 138 ns |
| `MultivariateT` | 10 | 272 ns |
| `MultivariateT` | 20 | 716 ns |

The cost grows with the dimension, so the limiter is the update of the
Cholesky factor and the triangular solve, both quadratic in the dimension. One
division per column in place of two changed nothing at 5 dimensions (138 ns
both ways), which rules the divisions out. No sampling profiler was installed,
so the split between the square roots, the rotations and the solve is not
measured.

The speedup falls from 11.0 at 1,000 points to 6.2 at 5,000. The univariate
model shows the same fall, from 15.0 to 5.3. The cause was not measured here.

## Agreement

This is the largest difference of a posterior probability between the backends,
over every run length and every observation, on the timed series.

| Series | Torch to Rust |
|---|---|
| Online, 1,000 points | 2.1e-5 |
| Online, 5,000 points | 7.1e-5 |
| Streaming, 10,000 points | 2.6e-5 |

The MAP run length after each observation is identical. The tests of
`bcp-core` hold the `f64` state within 1.5e-14 of `scipy`, of an enumeration of
all segmentations and of a float64 recursion, and within 2.4e-13 of exact
rational arithmetic at offsets up to 1e10 with the prior mean at the data.

## The univariate model did not slow down

The change moves the observation type of the extension from a float to a row.
Five runs of the Rust side of each univariate workload, after the change,
against the medians of the report of 2026-12-29:

| Workload | Before | After |
|---|---|---|
| Online, 1,000 points | 21.4 ms | 21.2 to 23.1 ms |
| Streaming `update`, 10,000 points | 407 ms | 406 to 413 ms |
| Streaming `update_many`, 10,000 points | 342 ms | 338 to 345 ms |

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. Torch is `master` at `35c36d9`, and the Rust side is this change on
  top of it. The extension is a release build.
- **Threads.** 1 on every side.
- **Precision.** The input is float64. The state is float32 on both backends.
- **Model.** `MultivariateT(dims=5)` with its default prior. The hazard is
  `constant_hazard(n / 4)` online and `constant_hazard(250)` in streaming, with
  `max_run_length=1000`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

A round counts only if other processes used less than 0.3 cores during each of
its runs. 18 more rounds did not count for this reason, and the JSON file
keeps them under `discarded`.

To repeat the measurements, build the extension as `rust/README.md` says. Then
run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads online_mv,update_mv,update_many_mv --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads online_mv
python benchmarks/rust_backend.py agreement --workloads online_mv,update_mv,update_many_mv
```
