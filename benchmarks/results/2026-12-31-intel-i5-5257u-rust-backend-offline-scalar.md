# The offline `NormalKnownVariance` and `Poisson` on the Rust backend, on an Intel i5-5257U

Through the public Python API, `backend="rust"` with
`offline_likelihoods.NormalKnownVariance` is 4.4 to 10 times as fast as
`backend="torch"` for the tables of `offline_changepoint_detection`, and 3.6 to
7.2 times as fast for `offline_changepoint_marginals`. With
`offline_likelihoods.Poisson` it is 4.0 to 9.1 and 2.2 to 4.0 times as fast.
Both backends detect the same changepoints in every timed run. The limiter is
the recursion for the marginals of `NormalKnownVariance` and for every table.
For the marginals of `Poisson` it is one `lgamma` per segment, half of the
kernel.

The claims came before the measurement:

| Model | Workload | Points | Claimed speedup | Measured |
|---|---|---|---|---|
| `NormalKnownVariance` | Table | 1,000 | at least 6 | 6.4 |
| `NormalKnownVariance` | Table | 2,000 | at least 4 | 4.4 |
| `NormalKnownVariance` | Marginals | 1,000 | at least 6 | 7.2 |
| `NormalKnownVariance` | Marginals | 4,000 | at least 3 | 3.6 |
| `Poisson` | Table | 1,000 | at least 5 | 5.4 |
| `Poisson` | Marginals | 1,000 | 2.5 to 4 | 4.0 |

The reasoning was that `NormalKnownVariance` calls no transcendental function
per segment, so it would match `StudentT`, and that `Poisson` pays one `lgamma`
per segment. Five claims hold. The marginals of `Poisson` measure 4.03, just
above the claimed range. One run of the first workload on a loaded machine
came before the claims, and it did not count.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Model | Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|---|
| `NormalKnownVariance` | Table | 500 | 232 ms (225 to 241) | 23.1 ms (22.4 to 28.9) | 10.0 (8.0 to 10.6) | 0.80 |
| `NormalKnownVariance` | Table | 1,000 | 606 ms (587 to 703) | 96.0 ms (94.0 to 98.7) | 6.4 (6.0 to 7.3) | 1.00 |
| `NormalKnownVariance` | Table | 2,000 | 1.75 s (1.72 to 1.82) | 0.397 s (0.389 to 0.477) | 4.4 (3.7 to 4.7) | 1.00 |
| `NormalKnownVariance` | Marginals | 1,000 | 220 ms (215 to 243) | 30.7 ms (29.9 to 33.0) | 7.2 (6.6 to 8.1) | 1.00 |
| `NormalKnownVariance` | Marginals | 2,000 | 512 ms (497 to 600) | 104 ms (103 to 110) | 4.9 (4.8 to 5.8) | 1.00 |
| `NormalKnownVariance` | Marginals | 4,000 | 1.33 s (1.28 to 1.35) | 0.369 s (0.364 to 0.379) | 3.6 (3.4 to 3.7) | 1.00 |
| `Poisson` | Table | 500 | 257 ms (228 to 275) | 28.2 ms (28.0 to 31.4) | 9.1 (7.3 to 9.8) | 1.00 |
| `Poisson` | Table | 1,000 | 552 ms (539 to 574) | 103 ms (102 to 107) | 5.4 (5.0 to 5.5) | 1.00 |
| `Poisson` | Table | 2,000 | 1.64 s (1.62 to 1.67) | 0.411 s (0.398 to 0.449) | 4.0 (3.6 to 4.1) | 1.00 |
| `Poisson` | Marginals | 1,000 | 194 ms (184 to 204) | 47.9 ms (47.7 to 48.4) | 4.0 (3.8 to 4.3) | 1.00 |
| `Poisson` | Marginals | 2,000 | 470 ms (467 to 520) | 167 ms (165 to 170) | 2.8 (2.8 to 3.1) | 1.00 |
| `Poisson` | Marginals | 4,000 | 1.33 s (1.29 to 1.37) | 0.619 s (0.617 to 0.626) | 2.2 (2.1 to 2.2) | 0.80 |

The F1 is the same on both backends. It is below 1 in two rows because the
detector misses a changepoint of the synthetic series there, on Torch too.

## Memory

| Model | Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|---|
| `NormalKnownVariance` | Table | 1,000 | 304 MiB | 265 MiB | 53.6 MiB | 19.1 MiB |
| `NormalKnownVariance` | Table | 2,000 | 465 MiB | 323 MiB | 214 MiB | 76.4 MiB |
| `NormalKnownVariance` | Marginals | 4,000 | 318 MiB | 247 MiB | 67.3 MiB | 0.1 MiB |
| `Poisson` | Table | 1,000 | 304 MiB | 266 MiB | 53.7 MiB | 19.1 MiB |
| `Poisson` | Table | 2,000 | 464 MiB | 323 MiB | 214 MiB | 76.2 MiB |
| `Poisson` | Marginals | 4,000 | 327 MiB | 246 MiB | 76.9 MiB | 0.1 MiB |

The increase is over the memory of the process after its warm-up on 40 points.
The tables dominate it, as with `StudentT`. The JSON file has every size.

## Where the Rust time goes

Medians of 7 runs in one process, on 1,000 points. The kernel is the call of
the extension with the prior already a table of numbers.

| | `NormalKnownVariance` | `Poisson` |
|---|---|---|
| Marginals, kernel | 20.0 ms | 36.7 ms |
| Marginals, the public function | 32.0 ms | 47.9 ms |
| Table, the public function | 100 ms | 101 ms |

The marginals evaluate each of the `n (n + 1) / 2` segments twice, so one
evaluation takes this long in the kernel:

| Likelihood | Per evaluation |
|---|---|
| `StudentT` | 30.6 ns |
| `NormalKnownVariance` | 19.7 ns |
| `Poisson` | 36.8 ns |
| `Poisson`, counts all 0 | 17.8 ns |

A series of zeros needs no `lgamma`, so the recursion and the rest of the
`Poisson` arithmetic take 17.8 ns and the `lgamma` of each segment takes about
19 ns, half of the kernel. `NormalKnownVariance` is within 2 ns of that floor:
the recursion limits it. We did not profile the kernel.

The public function adds 11 to 12 ms to the kernel for both models, a third of
the marginals of `NormalKnownVariance` at 1,000 points. We did not measure
which part of the Python side takes it.

The two tables take the same time, because the likelihood is 10 to 18 ms of
their 100 ms. The rows of `Pcp` take the rest, as with `StudentT`.

## Agreement

This is the largest difference of a log value between the backends, over every
finite entry. The same entries are finite on both.

| Model | Points | `Q` | `P` | `Pcp` | Marginals | Entries of `Pcp` below `exp(-745)` |
|---|---|---|---|---|---|---|
| `NormalKnownVariance` | 500 | 8.0e-13 | 4.5e-13 | 1.4e-12 | 1.1e-13 | 18,600 of 78,997 |
| `NormalKnownVariance` | 1,000 | 2.5e-12 | 4.5e-13 | 2.7e-12 | 4.5e-13 | 48,080 of 177,497 |
| `NormalKnownVariance` | 2,000 | 1.9e-11 | 1.8e-12 | 2.0e-11 | 9.1e-13 | 106,196 of 367,279 |
| `NormalKnownVariance` | 4,000 | | | | 1.8e-12 | |
| `Poisson` | 500 | 4.5e-12 | 7.3e-12 | 7.7e-12 | 4.3e-12 | 18,269 of 69,472 |
| `Poisson` | 1,000 | 7.0e-12 | 2.2e-11 | 1.7e-11 | 9.5e-12 | 46,765 of 155,465 |
| `Poisson` | 2,000 | 2.0e-11 | 4.4e-11 | 3.7e-11 | 1.5e-11 | 104,098 of 325,465 |
| `Poisson` | 4,000 | | | | 4.4e-11 | |

At 2,000 points `Q[0]` is -2,874 for `NormalKnownVariance` and -4,518 for
`Poisson`, so the differences are below 1e-14 of the value. `cargo test`
compares the Rust kernel with independent references, and `libbcpd/README.md`
lists those differences.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The code is commit `3e35074`, with uncommitted changes in
  documentation files only. The extension is a release build.
- **Threads.** 1 on every side.
- **Precision.** float64 input and float64 recursions on both backends.
- **Models.** The default `offline_likelihoods.NormalKnownVariance` on
  `make_data(n)` and the default `offline_likelihoods.Poisson` on
  `make_counts(n)`, both of `benchmarks/workloads.py`. The prior is
  `const_prior(p=1 / (n + 1))`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Another session ran a test suite on the machine during the first part of the
measurement. A round counts only if other processes used less than 0.3 cores
during each of its runs. 98 more rounds did not count for this reason, and the
JSON file keeps them under `discarded`. For each workload and size, every run
that counts detects the same changepoints. The file has 168 runs that count.

To repeat the measurements, build the extension as `libbcpd/README.md` says.
Then run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads offline_normal,marginals_normal,offline_poisson,marginals_poisson --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads offline_normal,marginals_normal,offline_poisson,marginals_poisson --rounds 7
python benchmarks/rust_backend.py agreement --workloads offline_normal,marginals_normal,offline_poisson,marginals_poisson
```
