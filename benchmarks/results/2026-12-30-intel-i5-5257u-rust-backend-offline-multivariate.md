# The offline `MultivariateT` on the Rust backend, on an Intel i5-5257U

Through the public Python API, `backend="rust"` with
`offline_likelihoods.MultivariateT` on 5 dimensions is 9.6 to 13.6 times as
fast as `backend="torch"` for the tables of `offline_changepoint_detection`,
and 6.6 to 9.2 times as fast for `offline_changepoint_marginals`. Both backends
detect the same changepoints in every timed run. The limiter is the arithmetic
of the likelihood, one update of rank one per segment.

The claim before the measurement was a speedup of 10 to 20 at 1,000 points,
from an estimate of 150 ns per segment in Rust against 2 to 3 µs in Torch. The
claim fails for both functions: the speedups are 9.6 and 6.6. The estimate for
Rust held, at 163 ns. Torch takes about 1.2 µs per segment, less than
estimated. A few unrecorded runs on a loaded machine came before the claim,
during development.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|
| `offline_changepoint_detection` | 500 | 518 ms (505 to 540) | 38.6 ms (38.2 to 39.3) | 13.6 (13.0 to 14.0) | 1.00 |
| `offline_changepoint_detection` | 1,000 | 1.42 s (1.38 to 1.47) | 0.148 s (0.144 to 0.159) | 9.6 (8.9 to 10.1) | 1.00 |
| `offline_changepoint_marginals` | 500 | 427 ms (422 to 435) | 46.6 ms (46.3 to 46.9) | 9.2 (9.1 to 9.3) | 1.00 |
| `offline_changepoint_marginals` | 1,000 | 1.16 s (1.12 to 1.20) | 0.175 s (0.173 to 0.183) | 6.6 (6.3 to 6.9) | 1.00 |

## Memory

| Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|
| `offline_changepoint_detection` | 500 | 266 MiB | 252 MiB | 12.8 MiB | 3.9 MiB |
| `offline_changepoint_detection` | 1,000 | 306 MiB | 267 MiB | 52.8 MiB | 19.0 MiB |
| `offline_changepoint_marginals` | 500 | 252 MiB | 248 MiB | 0 MiB | 0 MiB |
| `offline_changepoint_marginals` | 1,000 | 253 MiB | 248 MiB | 0.3 MiB | 0 MiB |

The increase is over the memory of the process after its warm-up on 40 points.
The tables dominate it, as with `StudentT`. The likelihood adds one Cholesky
factor and one row of values.

## Where the Rust time goes

Medians of 7 runs in one process, on 1,000 points. The kernel is the call of
the extension with the prior already a table of numbers.

| | Time |
|---|---|
| Marginals, kernel | 164 ms |
| Marginals, the public function | 174 ms |
| Table, the public function | 147 ms |

The marginals evaluate each of the `n (n + 1) / 2` segments twice, so one
evaluation takes this long in the kernel:

| Likelihood | Per evaluation |
|---|---|
| `StudentT` | 30.7 ns |
| `MultivariateT`, 1 dimension | 60.4 ns |
| `MultivariateT`, 2 dimensions | 86.0 ns |
| `MultivariateT`, 5 dimensions | 163 ns |
| `MultivariateT`, 10 dimensions | 313 ns |
| `MultivariateT`, 20 dimensions | 761 ns |

The kernel is 94% of the marginals at 5 dimensions. The recursion with
`StudentT` takes 30.7 ns per evaluation, likelihood included, so at least 130
of the 163 ns are the update of the Cholesky factor and the solve with it. Both
do about `dims^2 / 2` multiplications, and the update takes `dims` square
roots. The time grows more slowly than `dims^2` up to 10 dimensions, because a
fixed part of about 50 ns does not depend on the dimension. We did not profile
the kernel, and we did not try an update without square roots.

The table takes less time than the marginals because its one pass evaluates
each segment once. The rows of `Pcp` cost what they cost with `StudentT`.

## Agreement

This is the largest difference of a log value between the backends, over every
finite entry. The same entries are finite on both.

| Points | `Q` | `P` | `Pcp` | Marginals | Entries of `Pcp` below `exp(-745)` |
|---|---|---|---|---|---|
| 500 | 5.5e-12 | 4.1e-12 | 4.1e-12 | 1.8e-12 | 14,830 of 60,130 |
| 1,000 | 5.0e-12 | 1.3e-11 | 1.4e-11 | 2.7e-12 | 32,001 of 118,872 |

At 1,000 points `Q[0]` is -7,232, so 5.0e-12 is 7e-16 of the value.
`cargo test` compares the Rust kernel with independent references, and
`rust/README.md` lists those differences.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The code is commit `7988140`. Two documentation files had
  uncommitted changes, which is why the JSON file says `-dirty`. The extension
  is a release build.
- **Threads.** 1 on every side.
- **Precision.** float64 input and float64 recursions on both backends.
- **Model.** The default `offline_likelihoods.MultivariateT` and
  `const_prior(p=1 / (n + 1))`, on `make_data(n, dims=5)` of
  `benchmarks/workloads.py`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Other sessions used the machine during the measurement. A round counts only if
other processes used less than 0.3 cores during each of its runs. 20 more
rounds did not count for this reason, and the JSON file keeps them under
`discarded`. For each workload and size, every run that counts detects the same
changepoints. The file has 96 runs.

To repeat the measurements, build the extension as `rust/README.md` says. Then
run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads offline_mv,marginals_mv --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads offline_mv,marginals_mv --rounds 7
python benchmarks/rust_backend.py agreement --workloads offline_mv,marginals_mv
```
