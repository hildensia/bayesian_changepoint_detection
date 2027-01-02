# Performance

For GPUs and memory, see [Devices](devices.md).

## Speed

The time of both detectors grows with the square of the series length. With
`max_run_length`, the streaming detector takes constant time per observation.

### Across versions

Median times on an Apple M1 CPU with 4 threads and PyTorch 2.14. Version 0.4 is
the original NumPy code, and 1.0.0 is the first PyTorch release.

| Workload | 1.2.2 | 1.2.0 | 1.1.0 | 1.0.0 | 0.4 |
|---|---|---|---|---|---|
| Offline `StudentT`, 1,000 points | 0.61 s | 0.53 s | 3.1 s | 108 s (a) | 24 s |
| Offline `StudentT`, 2,000 points | 2.3 s | 2.0 s | 24 s | not run | 101 s |
| Offline `MultivariateT`, 5-D, 1,000 points | 0.97 s | 0.94 s | 3.4 s | 30 s | not available |
| Online `StudentT`, 1,000 points | 0.14 s | 0.16 s | 0.13 s | 39 s | 0.12 s |
| Online `StudentT`, 5,000 points | 1.5 s | 1.9 s | 1.8 s | not run | 2.0 s |
| Online `MultivariateT`, 5-D, 1,000 points | 0.34 s | 0.40 s | 0.37 s | 51 s (a) | crashes |
| Streaming, 50,000 points, `max_run_length=1000` | 7.2 s | 7.9 s | not available | not available | not available |

(a) This version also misses changes or reports wrong ones on this series.

The 1.2.2 column comes from a later run, so compare it with the others only
roughly.

### 1.4.0 against 1.3.1

Version 1.4.0 runs the online recursion on log probabilities, which fixes
[wrong results on series with very small densities](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/CHANGELOG.md)
and costs time. One run on an Intel i5-5257U with 2 threads and PyTorch 2.16
times both versions on the PyTorch backend:

| Workload | 1.4.0 | 1.3.1 |
|---|---|---|
| Offline `StudentT`, 1,000 points | 0.58 s | 0.57 s |
| Offline `StudentT`, 2,000 points | 1.6 s | 1.6 s |
| Offline `MultivariateT`, 5-D, 1,000 points | 1.3 s | 1.4 s |
| Offline marginals, `StudentT`, 2,000 points | 0.68 s | 0.71 s |
| Online `StudentT`, 1,000 points | 0.41 s | 0.34 s |
| Online `StudentT`, 5,000 points | 3.4 s | 2.6 s |
| Online `MultivariateT`, 5-D, 1,000 points | 0.81 s | 0.77 s |
| Streaming, 50,000 points, `max_run_length=1000` | 25 s | 22 s |

The online and streaming calls take 6% to 28% longer in 1.4.0. The offline
times differ by less than the noise of the run. Detections are the same in
both versions.

### 1.3.1 against 1.3.0

Version 1.3.0 changes nothing that affects the timings above. Version 1.3.1
fills the offline table faster from 400 points on. One run on an Intel i5-5257U
with 2 threads times both:

| Workload | 1.3.1 | 1.3.0 |
|---|---|---|
| Offline `StudentT`, 1,000 points | 0.59 s | 1.6 s |
| Offline `StudentT`, 2,000 points | 1.6 s | 8.1 s |
| Offline `MultivariateT`, 5-D, 1,000 points | 1.9 s | 2.6 s |

Detections are the same in both, and the online and streaming code did not
change. The noise of that run is large: the online and streaming times of the
two versions differ by up to 1.8 times.

The [profile report](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-29-intel-i5-5257u-profile.md)
says what limits each detector.

### Rust backend against PyTorch

`backend="rust"` runs the `StudentT`, `MultivariateT`, `NormalKnownVariance`
and `Poisson` detectors, online and offline, in a compiled extension. Offline
it also runs `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`. It is
experimental, and [Usage](usage.md#rust-backend-experimental) describes it.
Medians of 7 runs on an Intel i5-5257U with 1 thread, with the two backends
alternating in new processes. The runs are from 2026-12-29 to 2026-12-31, on
commits of `master` between 1.3.1 and 1.4.0. The reports in
[`benchmarks/results/`](https://github.com/hildensia/bayesian_changepoint_detection/tree/master/benchmarks/results)
name their commits:

| Workload | PyTorch | Rust | Speedup |
|---|---|---|---|
| Online, 1,000 points | 396 ms | 22.3 ms | 17.7 |
| Online, 5,000 points | 3.30 s | 0.512 s | 6.6 |
| Streaming `update`, 50,000 points, `max_run_length=1000` | 25.2 s | 2.22 s | 11.3 |
| Streaming `update_many`, the same series | 24.5 s | 1.83 s | 13.4 |
| Offline table, 1,000 points | 641 ms | 92.3 ms | 6.9 |
| Offline table, 2,000 points | 1.80 s | 0.382 s | 4.8 |
| Offline marginals, 1,000 points | 271 ms | 42.1 ms | 6.4 |
| Offline marginals, 4,000 points | 1.78 s | 0.553 s | 3.2 |

The four online and streaming rows come from a later run than the offline rows.

The online `MultivariateT` on 5 dimensions, measured the same way:

| Workload | PyTorch | Rust | Speedup |
|---|---|---|---|
| Online, 1,000 points | 824 ms | 75.2 ms | 11.0 |
| Online, 5,000 points | 10.9 s | 1.75 s | 6.2 |
| Streaming `update`, 10,000 points, `max_run_length=1000` | 12.1 s | 1.49 s | 8.1 |
| Streaming `update_many`, the same series | 12.2 s | 1.32 s | 9.2 |

The offline `MultivariateT` on 5 dimensions, measured the same way:

| Workload | PyTorch | Rust | Speedup |
|---|---|---|---|
| Offline table, 500 points | 518 ms | 38.6 ms | 13.6 |
| Offline table, 1,000 points | 1.42 s | 0.148 s | 9.6 |
| Offline marginals, 500 points | 427 ms | 46.6 ms | 9.2 |
| Offline marginals, 1,000 points | 1.16 s | 0.175 s | 6.6 |

The online `NormalKnownVariance` and `Poisson`, measured the same way:

| Model | Workload | PyTorch | Rust | Speedup |
|---|---|---|---|---|
| `NormalKnownVariance` | Online, 1,000 points | 306 ms | 14.7 ms | 20.8 |
| `NormalKnownVariance` | Online, 5,000 points | 2.37 s | 0.319 s | 7.4 |
| `NormalKnownVariance` | Streaming `update`, 10,000 points, `max_run_length=1000` | 3.66 s | 0.277 s | 13.1 |
| `NormalKnownVariance` | Streaming `update_many`, the same series | 3.60 s | 0.209 s | 17.1 |
| `Poisson` | Online, 1,000 points | 306 ms | 19.3 ms | 15.8 |
| `Poisson` | Online, 5,000 points | 2.71 s | 0.457 s | 5.9 |
| `Poisson` | Streaming `update`, 10,000 points, `max_run_length=1000` | 3.85 s | 0.380 s | 10.1 |
| `Poisson` | Streaming `update_many`, the same series | 3.82 s | 0.307 s | 12.5 |

The online `StudentT` with `negative_binomial_hazard`, which Rust takes as a
table of its values, measured the same way
([report](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-31-intel-i5-5257u-rust-backend-hazard.md)):

| Workload | Torch | Rust | Speedup |
|---|---|---|---|
| Online, 1,000 points | 470 ms | 23.1 ms | 20.4 |
| Online, 5,000 points | 3.88 s | 0.498 s | 7.7 |
| Streaming `update`, 10,000 points, `max_run_length=1000` | 5.70 s | 0.434 s | 13.1 |
| Streaming `update_many`, the same series | 5.78 s | 0.350 s | 16.2 |

`viterbi_changepoints` with the online `StudentT` and a constant hazard,
measured the same way
([report](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-31-intel-i5-5257u-rust-backend-viterbi.md)).
Its memory grows by 286 MiB during the call on Torch at 5,000 points, and by
0.1 MiB on Rust:

| Workload | Torch | Rust | Speedup |
|---|---|---|---|
| MAP segmentation, 1,000 points | 398 ms | 14.6 ms | 27.5 |
| MAP segmentation, 5,000 points | 3.30 s | 0.358 s | 9.3 |

The offline `NormalKnownVariance` and `Poisson`, measured the same way:

| Model | Workload | PyTorch | Rust | Speedup |
|---|---|---|---|---|
| `NormalKnownVariance` | Offline table, 1,000 points | 606 ms | 96.0 ms | 6.4 |
| `NormalKnownVariance` | Offline table, 2,000 points | 1.75 s | 0.397 s | 4.4 |
| `NormalKnownVariance` | Offline marginals, 1,000 points | 220 ms | 30.7 ms | 7.2 |
| `NormalKnownVariance` | Offline marginals, 4,000 points | 1.33 s | 0.369 s | 3.6 |
| `Poisson` | Offline table, 1,000 points | 552 ms | 103 ms | 5.4 |
| `Poisson` | Offline table, 2,000 points | 1.64 s | 0.411 s | 4.0 |
| `Poisson` | Offline marginals, 1,000 points | 194 ms | 47.9 ms | 4.0 |
| `Poisson` | Offline marginals, 4,000 points | 1.33 s | 0.619 s | 2.2 |

The offline `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood` on
5 dimensions, and the offline `StudentT`, `NormalKnownVariance` and `Poisson` on
5 dimensions, measured the same way:

| Model | Workload | Torch | Rust | Speedup |
|---|---|---|---|---|
| `IndependentFeaturesLikelihood` | Offline table, 1,000 points | 696 ms | 128 ms | 5.5 |
| `IndependentFeaturesLikelihood` | Offline marginals, 1,000 points | 441 ms | 140 ms | 3.1 |
| `FullCovarianceLikelihood` | Offline table, 1,000 points | 1.52 s | 0.228 s | 6.6 |
| `FullCovarianceLikelihood` | Offline marginals, 1,000 points | 1.19 s | 0.324 s | 3.7 |
| `StudentT` | Offline table, 1,000 points | 619 ms | 115 ms | 5.4 |
| `StudentT` | Offline table, 2,000 points | 1.85 s | 0.462 s | 3.9 |
| `StudentT` | Offline marginals, 1,000 points | 347 ms | 103 ms | 3.4 |
| `StudentT` | Offline marginals, 4,000 points | 3.04 s | 1.50 s | 2.0 |
| `NormalKnownVariance` | Offline table, 1,000 points | 607 ms | 99.4 ms | 6.1 |
| `NormalKnownVariance` | Offline table, 2,000 points | 1.75 s | 0.375 s | 4.7 |
| `NormalKnownVariance` | Offline marginals, 1,000 points | 272 ms | 48.6 ms | 5.6 |
| `NormalKnownVariance` | Offline marginals, 4,000 points | 2.13 s | 0.655 s | 3.3 |
| `Poisson` | Offline table, 1,000 points | 1.29 s | 0.294 s | 4.4 |
| `Poisson` | Offline table, 2,000 points | 5.35 s | 1.26 s | 4.2 |
| `Poisson` | Offline marginals, 1,000 points | 299 ms | 126 ms | 2.3 |
| `Poisson` | Offline marginals, 4,000 points | 3.03 s | 1.88 s | 1.6 |

The speedup is the median of the ratios within each round.

- **Detections.** Both backends report the same changepoints in every run.
- **Precision.** The online and streaming state is float32 on both backends,
  and the offline functions are float64 on both.
- **Latency.** One streaming `update` takes 42 µs at the median and 64 µs at
  the 99th percentile on Rust, against 486 µs and 844 µs on PyTorch.
- **Memory.** The offline table at 2,000 points peaks at 322 MiB on Rust and
  464 MiB on PyTorch. The online and streaming peaks are within 7 MiB of each
  other, except `update_many` (245 MiB on Rust, 274 MiB on PyTorch).
- **Import.** The package still imports PyTorch. It loads in 3.5 s without the
  extension and 3.6 s with it, and the ranges overlap.

Part of the speedup is less arithmetic, not a faster language. The Rust code
computes the Student-t constant of each run length once, where PyTorch computes
it at every step, and the offline table skips the half of the transition
matrix that is zero.

The [benchmark README](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/README.md#results)
links the report of each table, with the ranges, the agreement between the
backends, and what limits each one.

### Offline, probability at each position only

`offline_changepoint_marginals` returns what `torch.exp(Pcp).sum(0)` gives,
without the changepoint table. Measured on an Intel i5-5257U with 2 threads and
PyTorch 2.15, `StudentT` and `partial(bcpd.const_prior, p=1 / (T + 1))`:

| Series | `offline_changepoint_detection` | `offline_changepoint_marginals` |
|---|---|---|
| 20 real series of 1,440 points, median | 5.3 s, 103 MB | 0.46 s, 13 MB |
| The same, fastest to slowest | 4.1 to 7.1 s | 0.44 to 0.57 s |
| Synthetic, 2,880 points | 15 to 36 s, 389 MB | 1.2 s, 41 MB |
| Synthetic, 5,760 points | 109 to 204 s, 1.5 GB | 3.1 to 3.6 s, 149 MB |
| Real series of 23,770 points | not run (26 GB) | 97 s, 10 MB |

The real series are round-trip times, the minimum per 15 minutes, standardized.
The two functions agree to 1.4e-11 on them. The time of
`offline_changepoint_detection` depends on the data, because the number of rows
of `Pcp` does. The time of `offline_changepoint_marginals` does not.

## Accuracy on real series

We scored the detectors on 30 annotated series from the Turing Change Point
Dataset (van den Burg & Williams 2020). Higher is better. Every method uses its
default settings.

| Method | F1 | Covering |
|---|---|---|
| No changepoints at all | 0.668 | 0.575 |
| Published online detector (R package `ocp`) | 0.696 | 0.636 |
| This library, online, `viterbi_changepoints` | 0.694 | 0.637 |
| This library, online, `get_map_changepoints` | 0.571 | 0.566 |
| This library, offline | **0.739** | **0.664** |

`offline_changepoint_marginals` gives the offline row exactly.

For a finished series, use the offline detector. `get_map_changepoints` reports
changes as the data arrive. Without hindsight, trends and slow drifts restart
the run length, and it scores below reporting no changes at all.

## Reproduce these numbers

The [benchmark README](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/README.md)
has the commands and the protocol, and the
[results folder](https://github.com/hildensia/bayesian_changepoint_detection/tree/master/benchmarks/results)
has the raw data.
