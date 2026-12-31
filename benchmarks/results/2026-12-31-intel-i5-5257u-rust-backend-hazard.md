# A hazard that is not constant on the Rust backend, on an Intel i5-5257U

Through the public Python API, `backend="rust"` with
`negative_binomial_hazard` and the online `StudentT` is 7.7 to 20 times as fast
as `backend="torch"`. Rust evaluates the hazard function into a table before
the recursion, and Torch calls it before every observation. Both backends
detect the same changepoints in every timed run.

The claims came before the measurement, with no earlier run:

| Workload | Claimed speedup | Measured |
|---|---|---|
| Online, 1,000 points | at least 20 | 20.4 |
| Online, 5,000 points | at least 7 | 7.7 |
| Streaming `update`, 10,000 points, `max_run_length=1000` | at least 12 | 13.1 |
| Streaming `update_many`, the same series | at least 16 | 16.2 |

The reasoning was that the Rust kernel is the one of the constant hazard plus
one evaluation of the table, and that Torch pays for one call of the hazard
function per observation. With the constant hazard and `NormalKnownVariance`
the speedups were 21, 7, 13 and 17. All four claims hold.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|
| Online | 1,000 | 470 ms (459 to 490) | 23.1 ms (22.9 to 23.3) | 20.4 (19.8 to 21.0) | 1.00 |
| Online | 5,000 | 3.88 s (3.80 to 3.97) | 0.498 s (0.496 to 0.511) | 7.7 (7.5 to 8.0) | 1.00 |
| Streaming `update` | 10,000 | 5.70 s (5.58 to 5.97) | 0.434 s (0.429 to 0.498) | 13.1 (11.2 to 13.9) | 0.92 |
| Streaming `update_many` | 10,000 | 5.78 s (5.55 to 5.84) | 0.350 s (0.350 to 0.357) | 16.2 (15.9 to 16.6) | 0.92 |

The F1 is the same on both backends.

Latency of one `update` and one read of `map_run_length`, in microseconds:

| Side | p50 | p95 | p99 | max |
|---|---|---|---|---|
| Torch | 559 | 644 | 949 | 9,680 |
| Rust | 41.9 | 51.8 | 70.3 | 9,160 |

We did not find out which update takes the 9 ms on both sides. With
`max_run_length=1000` the table of 1,001 values is complete when the detector
is created, so no update evaluates the hazard.

## Memory

The peak RSS of the two sides differs by at most 2 MiB in every workload: 254
and 253 MiB for 1,000 points, 346 and 344 MiB for 5,000, where `R` takes 95
MiB on both. The JSON file has every value.

## Agreement

This is the largest difference of a probability between the backends, over
every entry of `R` and every update.

| Workload | Points | Largest difference | Same MAP run lengths |
|---|---|---|---|
| Online | 1,000 | 9.8e-6 | yes |
| Online | 5,000 | 7.2e-5 | yes |
| Streaming | 10,000 | 1.3e-5 | yes |

With the constant hazard the first two are 9.5e-6 and 7.2e-5.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The code is commit `519a086` with the changes of this report
  uncommitted. Documentation changed during and after the run. The extension
  is a release build.
- **Threads.** 1 on every side.
- **Precision.** float64 input and float32 state on both backends.
- **Model.** `online_likelihoods.StudentT(0.1, 0.1, 1, 0)` on `make_data(n)` of
  `benchmarks/workloads.py`. The hazard is `negative_binomial_hazard(3, 3 /
  mean)`, with a mean segment length of `n / 4` for the online workloads and
  250 for the streaming ones.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Other sessions worked on the machine during the measurement. A round counts
only if other processes used less than 0.3 cores during each of its runs. 32
more rounds did not count for this reason, and the JSON file keeps them under
`discarded`. The file has 56 runs that count.

To repeat the measurements, build the extension as `libbcpd/README.md` says.
Then run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads online_nb,update_nb,update_many_nb --rounds 7 --output <file>.json
python benchmarks/rust_backend.py agreement --workloads online_nb
```
