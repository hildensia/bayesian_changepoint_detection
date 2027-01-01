# The online `StudentT` on the Rust backend after #138, on an Intel i5-5257U

Through the public Python API, `backend="rust"` is 6.6 to 17.7 times as fast as
`backend="torch"` with the online `StudentT` and a constant hazard. Both
backends detect the same changepoints in every run.

This run replaces the timings of
[2026-12-29](2026-12-29-intel-i5-5257u-rust-backend.md), which came before pull
request #138. That change moved the Torch recursion to log space and made it
slower. We predicted each speedup before the run, as the old speedup times the
slowdown that the changelog gives for #138.

| Workload | Points | 2026-12-29 | Predicted | Measured |
|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 15.0 | 17.3 | 17.7 |
| `online_changepoint_detection` | 5,000 | 5.3 | 6.7 | 6.6 |
| Streaming, `update` | 50,000 | 9.6 | 11.7 | 11.3 |
| Streaming, `update_many` | 50,000 | 11.2 | 13.7 | 13.4 |

Between the two runs, the Torch medians rose by 20 to 32% and the Rust medians
by 3 to 8%. The medians of version 0.4, whose code is the same in both runs,
rose by 3 and 5%. So at least part of the Rust increase comes from the
machine. We did not time the old Rust code again to measure the rest.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Workload | Points | Torch | Rust | Speedup | 0.4 (NumPy) | F1 |
|---|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 396 ms (389 to 400) | 22.3 ms (21.9 to 22.9) | 17.7 (17.4 to 18.0) | 369 ms (365 to 399) | 1.00 |
| `online_changepoint_detection` | 5,000 | 3.30 s (3.20 to 3.50) | 0.512 s (0.486 to 0.570) | 6.6 (5.6 to 6.9) | 5.63 s (5.45 to 5.79) | 1.00 |
| Streaming, `update` | 10,000 | 4.84 s (4.77 to 5.00) | 0.432 s (0.426 to 0.436) | 11.2 (11.1 to 11.5) | | 0.92 |
| Streaming, `update` | 50,000 | 25.2 s (24.5 to 26.6) | 2.22 s (2.20 to 2.23) | 11.3 (11.0 to 12.0) | | 0.94 |
| Streaming, `update_many` | 10,000 | 4.84 s (4.68 to 4.94) | 0.352 s (0.348 to 0.363) | 13.7 (13.3 to 14.1) | | 0.92 |
| Streaming, `update_many` | 50,000 | 24.5 s (24.2 to 26.0) | 1.83 s (1.82 to 1.87) | 13.4 (13.1 to 14.2) | | 0.94 |

The table below has the latency of one `update` and one read of
`map_run_length`.

| Points | Backend | p50 | p95 | p99 |
|---|---|---|---|---|
| 10,000 | Torch | 479 µs (474 to 492) | 548 µs (534 to 570) | 664 µs (607 to 804) |
| 10,000 | Rust | 41.4 µs (41.1 to 41.7) | 52.2 µs (51.0 to 56.9) | 72.3 µs (55.5 to 75.0) |
| 50,000 | Torch | 486 µs (481 to 497) | 584 µs (544 to 764) | 844 µs (641 to 1,050) |
| 50,000 | Rust | 41.6 µs (41.4 to 42.1) | 51.4 µs (51.1 to 52.7) | 64.2 µs (60.8 to 73.5) |

## Memory and import

The median peaks of the two backends are within 7 MiB of each other, except for
`update_many` on 50,000 points.

| Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|
| `online_changepoint_detection` | 1,000 | 253 MiB | 249 MiB | 4.0 MiB | 3.9 MiB |
| `online_changepoint_detection` | 5,000 | 344 MiB | 340 MiB | 95.5 MiB | 95.5 MiB |
| Streaming, `update` | 50,000 | 276 MiB | 269 MiB | 26.6 MiB | 26.1 MiB |
| Streaming, `update_many` | 50,000 | 274 MiB | 245 MiB | 24.7 MiB | 0.1 MiB |

The increase is over the memory of the process after its warm-up.

The package imports in 3.49 s (3.46 to 3.78) with the extension blocked and in
3.55 s (3.44 to 4.12) with it. The ranges overlap. The first use of the
extension adds 0.2 ms.

## Where the Rust time goes

Each line adds one layer to the line above. Medians of 7 runs in one process.

| Online | 1,000 points | 5,000 points |
|---|---|---|
| Kernel, no matrix | 18.9 ms | 422 ms |
| Kernel and matrix, memory already mapped | 20.1 ms | 452 ms |
| Public function, new memory for `R` | 20.5 ms | 498 ms |

| Streaming, per observation | `max_run_length=1` | 250 | 1,000 |
|---|---|---|---|
| Kernel (`update_many`) | 0.23 µs | 9.36 µs | 35.0 µs |
| One native call per observation | 0.52 µs | 9.70 µs | 35.7 µs |
| Python method, float input | 2.05 µs | 11.4 µs | 38.2 µs |
| Python method, tensor input | 4.77 µs | 14.3 µs | 41.2 µs |

The limiter is still the arithmetic on each run length, about 34 ns per run
length and observation. The slope between a bound of 250 and one of 1,000 gives
that number. At a bound of 1,000 the kernel is 85% of an `update` with a tensor.

## Agreement

This is the largest difference of a posterior probability between the backends,
over every run length and every observation, on the timed series.

| Series | Largest difference | Same MAP run lengths |
|---|---|---|
| Online, 1,000 points | 9.5e-6 | yes |
| Online, 5,000 points | 7.2e-5 | yes |
| Streaming, 50,000 points | 1.5e-5 | yes |

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The commit is `v1.3.1-28-g369e15c`. Its library code is `master` at
  `9c6bf55`. The extension is a release build.
- **Threads.** 1 on every side.
- **Precision.** The input is float64. The state is float32 on Torch and Rust, and
  float64 in version 0.4.
- **Model.** `StudentT(alpha=0.1, beta=0.1, kappa=1, mu=0)`. The hazard is
  `constant_hazard(n / 4)` online and `constant_hazard(250)` in streaming, with
  `max_run_length=1000`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Other sessions worked on the machine during the measurement. A round counts
only if other processes used less than 0.3 cores during each of its runs. 66
more rounds did not count for this reason, 43 of them on 5,000 online points,
and the JSON file keeps them under `discarded`. With those rounds included, the
median speedups are 17.8, 6.8, 11.4, 11.2, 13.7, and 13.5, in the order of the
timings table. For each workload and size, every run in the file detects the
same changepoints, version 0.4 included.

To repeat the measurements, build the extension as `libbcpd/README.md` says.
Then run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads online,update,update_many --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads online,update,update_many --rounds 7
python benchmarks/rust_backend.py agreement --workloads online,update,update_many
```
