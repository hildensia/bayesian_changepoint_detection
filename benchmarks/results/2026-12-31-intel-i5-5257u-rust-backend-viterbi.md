# `viterbi_changepoints` on the Rust backend, on an Intel i5-5257U

Through the public Python API, `viterbi_changepoints` with `backend="rust"`
and the online `StudentT` is 27.5 times as fast as `backend="torch"` on 1,000
points and 9.3 times on 5,000. Both backends return the same path in every
timed run.

The claims came before the measurement. The only earlier run was one untimed
comparison on 400 points.

| Workload | Claimed speedup | Measured |
|---|---|---|
| 1,000 points | at least 15 | 27.5 |
| 5,000 points | at least 10 | 9.3 |

The first claim holds and the second does not. The reasoning was that Rust
writes no table, and that Torch pays for tensor calls per observation and for
two tables of `(T + 1)^2` entries. From 1,000 to 5,000 points the Rust time
grows 25 times, as `T^2` does, and the Torch time 8.3 times, because at 1,000
points most of it is the cost of the calls. The claim for 5,000 points did
not count that.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Points | Torch | Rust | Speedup |
|---|---|---|---|
| 1,000 | 398 ms (367 to 473) | 14.6 ms (14.3 to 14.9) | 27.5 (24.7 to 31.9) |
| 5,000 | 3.30 s (3.23 to 3.75) | 0.358 s (0.351 to 0.363) | 9.3 (9.0 to 10.3) |

Where the Rust time goes, from `breakdown`:

| Points | Kernel | Public function | Kernel of the online detector, no matrix |
|---|---|---|---|
| 1,000 | 14.1 ms | 14.5 ms | 18.9 ms |
| 5,000 | 349 ms | 353 ms | 418 ms |

The kernel is the call of the extension. The public function adds the checks
of the arguments and the conversion of the result.

## Memory

This is the growth of the peak RSS during the call.

| Points | Torch | Rust |
|---|---|---|
| 1,000 | 11.6 MiB | 0 MiB |
| 5,000 | 286 MiB | 0.1 MiB |

Torch keeps a float32 score and an int64 predecessor for each of `(T + 1)^2`
entries, which is 286 MiB at 5,000 points. Rust keeps one column of scores
and one predecessor per observation.

## Agreement

`agreement` compares the whole path of the two backends, on the series of the
benchmark at 1,000 and 5,000 points. The paths are equal in all ten cases:
`StudentT`, `NormalKnownVariance`, `Poisson` and `MultivariateT` on 5
dimensions with the constant hazard, and `StudentT` with
`negative_binomial_hazard`.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.15.2, torch 2.16.0, NumPy 2.6.0, rustc
  1.99.1. The code is commit `379c9d2` with the benchmark workload and
  documentation uncommitted. The extension is a release build.
- **Threads.** 1 on every side.
- **Precision.** float64 input. Torch keeps float32 scores and Rust float64.
- **Model.** `online_likelihoods.StudentT(0.1, 0.1, 1, 0)` on `make_data(n)` of
  `benchmarks/workloads.py`, with `partial(constant_hazard, n / 4)`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Other sessions worked on the machine during the measurement. A round counts
only if other processes used less than 0.3 cores during each of its runs. 89
more rounds did not count for this reason, and the JSON file keeps them under
`discarded`. The file has 28 runs that count.

To repeat the measurements, build the extension as `libbcpd/README.md` says.
Then run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads viterbi --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads viterbi
python benchmarks/rust_backend.py agreement --workloads viterbi
```
