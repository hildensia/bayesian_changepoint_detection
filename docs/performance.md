# Performance

This page has timings across versions and accuracy on annotated real series.
[Devices](devices.md) covers GPUs and memory.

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
roughly. The offline code did not change between 1.2.0 and 1.2.2. The streaming
row of that column works out to 144 µs per observation.

### 1.3.1 against 1.3.0

Versions 1.3.0 and 1.3.1 have no column above. The Apple M1 was not available
for the 1.3.0 release. That version adds `offline_changepoint_marginals`, which
the next section times, and changes nothing that affects the timings above.

Version 1.3.1 changes the offline table from 400 points on. One run on an Intel
i5-5257U with 2 threads times both versions:

| Workload | 1.3.1 | 1.3.0 |
|---|---|---|
| Offline `StudentT`, 1,000 points | 0.59 s | 1.6 s |
| Offline `StudentT`, 2,000 points | 1.6 s | 8.1 s |
| Offline `MultivariateT`, 5-D, 1,000 points | 1.9 s | 2.6 s |

Detections are the same in both. The online and streaming code did not change.
The two versions differ there by up to 1.8 times, which is noise from that one
run.

The [benchmark README](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/README.md#results)
lists the other runs on that Intel machine. The
[profile report](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-29-intel-i5-5257u-profile.md)
says what limits each detector.

### Offline, probability at each position only

`offline_changepoint_marginals` returns what `torch.exp(Pcp).sum(0)` gives,
without the changepoint table. Measured on an Intel i5-5257U with 2 threads and
PyTorch 2.15, `StudentT` and `const_prior(p=1 / (T + 1))`:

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

`offline_changepoint_marginals` gives the offline row exactly. On each of the 31
series that the offline detector runs on, it reports the same changepoints, with
probabilities within 3.2e-12 of those of `offline_changepoint_detection`. The
benchmark scores both.

For a finished series, use the offline detector. `get_map_changepoints` reports
changes as the data arrive. Without hindsight, it scores below reporting no
changes at all.

## Reproduce these numbers

The [benchmark README](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/README.md)
has the commands and the protocol, and the
[results folder](https://github.com/hildensia/bayesian_changepoint_detection/tree/master/benchmarks/results)
has the raw data.
