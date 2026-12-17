# Performance

## Speed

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
roughly. The offline code did not change between 1.2.0 and 1.2.2.

The time of both detectors grows with the square of the series length. With
`max_run_length`, the streaming detector takes constant time per observation,
144 µs here. [Devices](devices.md) covers GPUs and memory.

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

For a finished series, use the offline detector. `get_map_changepoints` reports
changes as the data arrive. Without hindsight, it scores below reporting no
changes at all.

## Reproduce these numbers

The [benchmark README](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/README.md)
has the commands and the protocol, and the
[results folder](https://github.com/hildensia/bayesian_changepoint_detection/tree/master/benchmarks/results)
has the raw data.
