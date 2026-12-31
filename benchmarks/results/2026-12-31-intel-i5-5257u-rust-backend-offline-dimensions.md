# The rest of the offline likelihoods on the Rust backend, on an Intel i5-5257U

Through the public Python API on series of 5 dimensions, `backend="rust"` is
3.9 to 9.7 times as fast as `backend="torch"` for the tables of
`offline_changepoint_detection`, and 1.6 to 5.6 times as fast for
`offline_changepoint_marginals`. The models are
`IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`, and
`StudentT`, `NormalKnownVariance` and `Poisson` with one model per dimension.
Both backends detect the same changepoints in every timed run.

The claims came before the measurement:

| Model | Workload | Points | Claimed speedup | Measured |
|---|---|---|---|---|
| `IndependentFeaturesLikelihood` | Table | 1,000 | at least 4 | 5.5 |
| `IndependentFeaturesLikelihood` | Marginals | 1,000 | at least 2.5 | 3.1 |
| `FullCovarianceLikelihood` | Table | 1,000 | at least 4 | 6.6 |
| `FullCovarianceLikelihood` | Marginals | 1,000 | at least 3 | 3.7 |
| `StudentT` | Table | 2,000 | at least 3 | 3.9 |
| `StudentT` | Marginals | 4,000 | at least 1.8 | 2.0 |
| `NormalKnownVariance` | Marginals | 4,000 | at least 2 | 3.3 |
| `Poisson` | Marginals | 4,000 | at least 1.3 | 1.6 |

The reasoning was that both backends do the same arithmetic per segment: one
logarithm per dimension, or one factorization of a 5 by 5 matrix. Torch adds a
fixed cost per row, so the gap narrows as the series grows. `Poisson` pays one
`lgamma` per segment and dimension on both. All eight claims hold. One run of
seven of the workloads on a loaded machine came before the claims, and it did
not count.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Model | Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|---|
| `IndependentFeaturesLikelihood` | Table | 500 | 289 ms (275 to 354) | 33.6 ms (33.0 to 34.9) | 8.6 (8.2 to 10.5) | 0.00 |
| `IndependentFeaturesLikelihood` | Table | 1,000 | 696 ms (674 to 733) | 128 ms (127 to 132) | 5.5 (5.1 to 5.8) | 0.00 |
| `IndependentFeaturesLikelihood` | Marginals | 500 | 186 ms (177 to 209) | 37.5 ms (37.4 to 39.6) | 4.9 (4.7 to 5.6) | 0.00 |
| `IndependentFeaturesLikelihood` | Marginals | 1,000 | 441 ms (428 to 550) | 140 ms (138 to 143) | 3.1 (3.1 to 3.9) | 0.00 |
| `FullCovarianceLikelihood` | Table | 500 | 555 ms (539 to 613) | 58.4 ms (57.9 to 64.9) | 9.3 (8.8 to 10.3) | 0.00 |
| `FullCovarianceLikelihood` | Table | 1,000 | 1.52 s (1.50 to 1.53) | 0.228 s (0.227 to 0.245) | 6.6 (6.2 to 6.7) | 0.00 |
| `FullCovarianceLikelihood` | Marginals | 500 | 450 ms (429 to 456) | 83.5 ms (83.0 to 88.6) | 5.3 (5.1 to 5.5) | 0.00 |
| `FullCovarianceLikelihood` | Marginals | 1,000 | 1.19 s (1.18 to 1.22) | 0.324 s (0.320 to 0.343) | 3.7 (3.4 to 3.8) | 0.00 |
| `StudentT` | Table | 500 | 247 ms (238 to 278) | 30.0 ms (29.6 to 33.8) | 8.3 (8.0 to 8.7) | 1.00 |
| `StudentT` | Table | 1,000 | 619 ms (606 to 669) | 115 ms (113 to 121) | 5.4 (5.1 to 5.9) | 1.00 |
| `StudentT` | Table | 2,000 | 1.85 s (1.77 to 1.87) | 0.462 s (0.455 to 0.472) | 3.9 (3.8 to 4.1) | 1.00 |
| `StudentT` | Marginals | 1,000 | 347 ms (340 to 355) | 103 ms (101 to 104) | 3.4 (3.3 to 3.4) | 1.00 |
| `StudentT` | Marginals | 2,000 | 983 ms (954 to 1,005) | 389 ms (387 to 393) | 2.5 (2.5 to 2.6) | 1.00 |
| `StudentT` | Marginals | 4,000 | 3.04 s (3.00 to 3.13) | 1.50 s (1.49 to 1.50) | 2.0 (2.0 to 2.1) | 1.00 |
| `NormalKnownVariance` | Table | 500 | 237 ms (231 to 280) | 24.1 ms (23.9 to 24.8) | 9.7 (9.6 to 11.7) | 1.00 |
| `NormalKnownVariance` | Table | 1,000 | 607 ms (587 to 733) | 99.4 ms (97.5 to 110) | 6.1 (5.7 to 7.4) | 1.00 |
| `NormalKnownVariance` | Table | 2,000 | 1.75 s (1.70 to 1.84) | 0.375 s (0.372 to 0.387) | 4.7 (4.5 to 4.9) | 1.00 |
| `NormalKnownVariance` | Marginals | 1,000 | 272 ms (266 to 278) | 48.6 ms (48.0 to 50.5) | 5.6 (5.4 to 5.7) | 1.00 |
| `NormalKnownVariance` | Marginals | 2,000 | 727 ms (706 to 738) | 175 ms (174 to 178) | 4.2 (4.0 to 4.2) | 1.00 |
| `NormalKnownVariance` | Marginals | 4,000 | 2.13 s (2.07 to 2.17) | 0.655 s (0.648 to 0.665) | 3.3 (3.2 to 3.3) | 1.00 |
| `Poisson` | Table | 500 | 377 ms (375 to 401) | 68.6 ms (67.9 to 108) | 5.5 (3.5 to 5.8) | 1.00 |
| `Poisson` | Table | 1,000 | 1.29 s (1.27 to 1.31) | 0.294 s (0.288 to 0.403) | 4.4 (3.2 to 4.5) | 1.00 |
| `Poisson` | Table | 2,000 | 5.35 s (5.18 to 5.42) | 1.26 s (1.23 to 1.34) | 4.2 (4.0 to 4.4) | 1.00 |
| `Poisson` | Marginals | 1,000 | 299 ms (288 to 368) | 126 ms (126 to 128) | 2.3 (2.3 to 2.9) | 1.00 |
| `Poisson` | Marginals | 2,000 | 894 ms (877 to 923) | 483 ms (480 to 489) | 1.9 (1.8 to 1.9) | 1.00 |
| `Poisson` | Marginals | 4,000 | 3.03 s (3.00 to 3.08) | 1.88 s (1.87 to 1.89) | 1.6 (1.6 to 1.6) | 1.00 |

The F1 is the same on both backends. It is 0 for
`IndependentFeaturesLikelihood` and `FullCovarianceLikelihood` because no
position reaches a probability of 0.5 on this series, on Torch too. On 1,000
points the largest is 0.28 and 0.41, 3 positions before the first changepoint.
Both are zero-mean models, and the series changes its mean.

## Memory

| Model | Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|---|
| `IndependentFeaturesLikelihood` | Table | 1,000 | 304 MiB | 265 MiB | 53.6 MiB | 19.1 MiB |
| `IndependentFeaturesLikelihood` | Marginals | 1,000 | 251 MiB | 246 MiB | 1.0 MiB | 0.0 MiB |
| `FullCovarianceLikelihood` | Table | 1,000 | 306 MiB | 266 MiB | 53.0 MiB | 19.1 MiB |
| `FullCovarianceLikelihood` | Marginals | 1,000 | 253 MiB | 247 MiB | 0.1 MiB | 0.0 MiB |
| `StudentT` | Table | 1,000 | 305 MiB | 266 MiB | 53.4 MiB | 19.1 MiB |
| `StudentT` | Table | 2,000 | 465 MiB | 323 MiB | 213.7 MiB | 76.2 MiB |
| `StudentT` | Marginals | 4,000 | 376 MiB | 247 MiB | 125.2 MiB | 0.0 MiB |
| `NormalKnownVariance` | Table | 1,000 | 305 MiB | 266 MiB | 53.8 MiB | 19.0 MiB |
| `NormalKnownVariance` | Table | 2,000 | 465 MiB | 323 MiB | 213.6 MiB | 76.2 MiB |
| `NormalKnownVariance` | Marginals | 4,000 | 315 MiB | 247 MiB | 64.9 MiB | 0.0 MiB |
| `Poisson` | Table | 1,000 | 305 MiB | 266 MiB | 53.8 MiB | 19.1 MiB |
| `Poisson` | Table | 2,000 | 465 MiB | 323 MiB | 213.7 MiB | 76.2 MiB |
| `Poisson` | Marginals | 4,000 | 323 MiB | 246 MiB | 72.4 MiB | 0.0 MiB |

The increase is over the memory of the process after its warm-up on 40 points.
The tables dominate it, as with one dimension. The JSON file has every size.

## Where the Rust time goes

We did not profile the kernel or time it apart from the public function.
These comparisons of the medians above are what the run shows:

- The table of `StudentT` on 5 dimensions takes 115 ms at 1,000 points and
  the table of `NormalKnownVariance` 99.4 ms. On one dimension the earlier
  report measured 96.0 ms for `NormalKnownVariance`, so the rows of `Pcp`
  still take most of a table.
- The marginals grow with the dimensions. At 4,000 points
  `NormalKnownVariance` takes 0.655 s on 5 dimensions and took 0.369 s on
  one, and `Poisson` takes 1.88 s and took 0.619 s.
- `FullCovarianceLikelihood` factors a 5 by 5 matrix per segment. Its
  marginals take 324 ms at 1,000 points, 2.3 times those of
  `IndependentFeaturesLikelihood`.

## Agreement

This is the largest difference of a log value between the backends, over every
finite entry. The same entries are finite on both.

| Model | Points | `Q` | `P` | `Pcp` | Marginals | Entries of `Pcp` below `exp(-745)` |
|---|---|---|---|---|---|---|
| `IndependentFeaturesLikelihood` | 500 | 1.3e-11 | 1.5e-11 | 2.0e-11 | 2.3e-12 | 13,855 of 56,854 |
| `IndependentFeaturesLikelihood` | 1,000 | 6.9e-11 | 1.1e-11 | 4.8e-11 | 5.5e-12 | 30,224 of 114,497 |
| `FullCovarianceLikelihood` | 500 | 5.9e-12 | 1.3e-11 | 1.0e-11 | 4.1e-12 | 16,557 of 71,122 |
| `FullCovarianceLikelihood` | 1,000 | 7.3e-12 | 1.3e-11 | 1.1e-11 | 8.2e-12 | 38,031 of 145,439 |
| `StudentT` | 500 | 3.2e-12 | 2.7e-12 | 3.6e-12 | 1.4e-12 | 15,886 of 65,754 |
| `StudentT` | 1,000 | 9.1e-12 | 4.5e-12 | 9.3e-12 | 1.8e-12 | 34,870 of 133,560 |
| `StudentT` | 2,000 | 3.1e-11 | 1.3e-11 | 3.7e-11 | 5.5e-12 | 71,031 of 255,222 |
| `StudentT` | 4,000 | | | | 1.5e-11 | |
| `NormalKnownVariance` | 500 | 3.6e-12 | 9.1e-13 | 4.8e-12 | 1.4e-12 | 17,811 of 73,710 |
| `NormalKnownVariance` | 1,000 | 1.4e-11 | 2.7e-12 | 1.2e-11 | 1.8e-12 | 39,591 of 152,139 |
| `NormalKnownVariance` | 2,000 | 7.3e-11 | 5.5e-12 | 7.3e-11 | 5.5e-12 | 79,927 of 296,065 |
| `NormalKnownVariance` | 4,000 | | | | 7.3e-12 | |
| `Poisson` | 500 | 7.3e-12 | 2.9e-11 | 2.3e-11 | 8.2e-12 | 21,468 of 56,854 |
| `Poisson` | 1,000 | 2.0e-11 | 6.0e-11 | 4.5e-11 | 2.2e-11 | 51,266 of 122,354 |
| `Poisson` | 2,000 | 5.5e-11 | 1.5e-10 | 1.1e-10 | 5.1e-11 | 102,869 of 240,250 |
| `Poisson` | 4,000 | | | | 9.5e-11 | |

`|Q[0]|` is 7,759 for `IndependentFeaturesLikelihood` at 1,000 points and
22,353 for `Poisson` at 2,000, so the differences are below 1e-14 of the
value. `cargo test` compares the Rust kernel with independent references, and
`libbcpd/README.md` lists those differences.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The code is commit `519a086` with the changes of this report
  uncommitted. After the run, only the order of the errors of
  `PerDimension::new`, tests and documentation changed. The extension is a
  release build.
- **Threads.** 1 on every side.
- **Precision.** float64 input and float64 recursions on both backends.
- **Models.** The default `offline_likelihoods` classes. The series is
  `make_data(n, dims=5)` of `benchmarks/workloads.py`, and
  `make_counts(n, dims=5)` for `Poisson`. The prior is
  `const_prior(p=1 / (n + 1))`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Two other sessions worked on the machine during the measurement. A round
counts only if other processes used less than 0.3 cores during each of its
runs. 181 more rounds did not count for this reason, and the JSON file keeps
them under `discarded`. For each workload and size, every run that counts
detects the same changepoints. The file has 392 runs that count.

To repeat the measurements, build the extension as `libbcpd/README.md` says.
Then run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads offline_independent,marginals_independent,offline_full,marginals_full,offline_columns,marginals_columns,offline_normal_columns,marginals_normal_columns,offline_poisson_columns,marginals_poisson_columns --rounds 7 --output <file>.json
python benchmarks/rust_backend.py agreement --workloads offline_independent,offline_full,offline_columns,offline_normal_columns,offline_poisson_columns
```
