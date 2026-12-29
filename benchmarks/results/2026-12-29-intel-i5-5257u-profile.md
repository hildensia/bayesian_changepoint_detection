# What limits version 1.3.1 on an Intel i5-5257U

This report is the baseline for the Rust backend. The online detector, the
streaming detector and `offline_changepoint_marginals` spend most of their time
on the fixed cost of tensor operations, not on arithmetic. The offline table
spends about a third of its time on arithmetic.

| Workload | Limiter |
|---|---|
| Online, 1,000 points | Fixed cost per step, 268 µs of 307 µs |
| Online, 5,000 points | Fixed cost per step, about two thirds of the step. Arithmetic is the other third |
| Streaming, `max_run_length=1000` | Fixed cost per step, about 85% of 385 µs |
| Offline table, 1,000 points | Tensor overhead in the backward pass, and arithmetic in the rows of `Pcp` |
| Offline marginals, 1,000 points | Tensor overhead, 89% of the samples with Python and allocation |

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, AVX2, 8 GB of
  RAM of which about 1 GB was free. Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0. The
  package code is 1.3.1. The commit, `v1.3.1-2-ge12edfd`, changes only
  `benchmarks/` and `tests/`.
- **Threads.** 1 (`--threads 1`) and 2 (PyTorch's default here).
- **Precision.** The input is float64. The online and streaming state is
  float32. The offline recursions are float64.
- **Warm or cold.** Each case is a new process with one warm-up call before each
  timed call. The import is measured in another new process, with its files
  usually cached by the operating system.

Test suites of another project used one to three cores for much of the session.
The first attempt at both files was discarded for this reason. In the
published files, 24 of the 42 cases were measured more than once, because other
processes used more than 0.3 cores or the runs spread by more than 1.25 times.
The first round of repeats ran `--rerun` on the 1-thread file. For the later
repeats, a local script that is not in the repository waited before each case
for 10 seconds with less than 0.25 cores in use. It then called
`performance.rerun`. The last
measurement is the result, and `superseded` keeps the 55 earlier ones. All 97
measurements detect the same changepoints as the published one of their case.

## Timings

These are medians of 5 runs, with the fastest and slowest run in parentheses.
The memory column is from the 1-thread file.

| Workload | Points | 1 thread | 2 threads (default) | F1 | Peak memory increase |
|---|---|---|---|---|---|
| Offline table, `StudentT` | 250 | 0.103 s (0.103 to 0.108) | 0.0965 s (0.096 to 0.0977) | 1.00 | 0 MiB |
| Offline table, `StudentT` | 500 | 0.253 s (0.249 to 0.274) | 0.233 s (0.226 to 0.252) | 0.80 | 15 MiB |
| Offline table, `StudentT` | 1,000 | 0.63 s (0.626 to 0.633) | 0.567 s (0.551 to 0.612) | 1.00 | 54 MiB |
| Offline table, `StudentT` | 2,000 | 1.82 s (1.79 to 1.82) | 1.52 s (1.49 to 1.59) | 1.00 | 213 MiB |
| Offline table, 5-D `MultivariateT` | 250 | 0.212 s (0.21 to 0.22) | 0.212 s (0.203 to 0.235) | 0.80 | 0 MiB |
| Offline table, 5-D `MultivariateT` | 500 | 0.525 s (0.521 to 0.549) | 0.485 s (0.477 to 0.529) | 1.00 | 13 MiB |
| Offline table, 5-D `MultivariateT` | 1,000 | 1.39 s (1.38 to 1.44) | 1.26 s (1.24 to 1.27) | 1.00 | 53 MiB |
| Offline marginals, `StudentT` | 250 | 0.0596 s (0.0595 to 0.0605) | 0.0581 s (0.0577 to 0.0585) | 1.00 | 0 MiB |
| Offline marginals, `StudentT` | 500 | 0.127 s (0.126 to 0.13) | 0.122 s (0.121 to 0.126) | 0.80 | 0 MiB |
| Offline marginals, `StudentT` | 1,000 | 0.281 s (0.271 to 0.336) | 0.268 s (0.267 to 0.303) | 1.00 | 0 MiB |
| Offline marginals, `StudentT` | 2,000 | 0.651 s (0.639 to 0.66) | 0.652 s (0.634 to 0.655) | 1.00 | 20 MiB |
| Online, `StudentT` | 250 | 0.0699 s (0.0695 to 0.0705) | 0.0685 s (0.068 to 0.0771) | 1.00 | 0 MiB |
| Online, `StudentT` | 500 | 0.144 s (0.143 to 0.144) | 0.164 s (0.156 to 0.175) | 1.00 | 0 MiB |
| Online, `StudentT` | 1,000 | 0.332 s (0.329 to 0.336) | 0.328 s (0.327 to 0.335) | 1.00 | 8 MiB |
| Online, `StudentT` | 2,000 | 0.754 s (0.746 to 0.767) | 0.787 s (0.773 to 0.962) | 0.86 | 30 MiB |
| Online, `StudentT` | 5,000 | 2.86 s (2.81 to 3.38) | 2.63 s (2.53 to 2.83) | 1.00 | 191 MiB |
| Online, 5-D `MultivariateT` | 250 | 0.139 s (0.138 to 0.146) | 0.133 s (0.131 to 0.148) | 1.00 | 0 MiB |
| Online, 5-D `MultivariateT` | 500 | 0.315 s (0.311 to 0.32) | 0.296 s (0.293 to 0.319) | 1.00 | 0 MiB |
| Online, 5-D `MultivariateT` | 1,000 | 0.77 s (0.761 to 0.787) | 0.755 s (0.747 to 0.792) | 1.00 | 8 MiB |
| Streaming, `max_run_length=1000` | 10,000 | 4.39 s (4.38 to 4.42) | 4.28 s (4.13 to 4.33) | 0.92 | 7 MiB |
| Streaming, `max_run_length=1000` | 50,000 | 20.6 s (20.5 to 21.1) | 21.1 s (20.9 to 21.7) | 0.94 | 26 MiB |

F1 is below 1 in the same cases as in `2026-12-20-intel-i5-5257u-cpu.json`, with
the same values.

| Streaming | Threads | p50 | p95 | p99 | Observations per second |
|---|---|---|---|---|---|
| 10,000 points | 1 | 436 µs | 484 µs | 653 µs | 2,277 |
| 50,000 points | 1 | 398 µs | 485 µs | 741 µs | 2,424 |
| 10,000 points | 2 | 408 µs | 570 µs | 812 µs | 2,336 |
| 50,000 points | 2 | 408 µs | 475 µs | 677 µs | 2,371 |

The import takes 3.57 s (3.48 to 5.00, 21 processes). `import torch` is 3.55 s of
that, so the package itself adds about 0.02 s.

The two thread counts ran at different times, not alternately, so small
differences between them mean nothing. The second thread helps the offline table
at 2,000 points (1.82 s to 1.52 s). It does not change streaming.

## Online and streaming

### Fixed cost and arithmetic per step

`profile_detectors.py steps` fits the time of a step to
`fixed + slope * run lengths held`, with no profiler attached and 1 thread. The
table gives two sets of 5 runs per row.

| Workload | Mean per observation | Fixed | Slope per run length | Fixed share |
|---|---|---|---|---|
| Online, 1,000 points | 307, 310 µs | 268, 268 µs | 70, 75 ns | 89%, 88% |
| Online, 5,000 points | 449, 421 µs | 320, 269 µs | 57, 56 ns | 69%, 66% |
| Streaming, no bound, 5,000 points | 454, 459 µs | 287, 299 µs | 65, 60 ns | 64%, 67% |
| Streaming, `max_run_length=1000` | 390, 385 µs | not fitted | not fitted | |
| Streaming, `max_run_length=1` | 370, 344 µs | not fitted | not fitted | |

The floor is therefore about 270 µs per observation for the online detector.
With `max_run_length`, the floor is about 340 µs, because each step also prunes
and normalizes again. A detector that holds two run lengths takes about 90% as
long as one that holds 1,001. The mean for `max_run_length=1` varies by up to
20% between runs.

### Samples by kind of work

py-spy sampled the native stacks at 200 Hz with 1 thread. "Kernel arithmetic" is
time inside the loops of PyTorch, the vector math libraries, and block copies.
"Tensor overhead" is the rest of PyTorch: argument parsing, dispatch, shape and
type checks, and tensor objects.

| Workload | Kernel arithmetic | Tensor overhead | Allocation | Python interpreter |
|---|---|---|---|---|
| Online, 1,000 points | 8% | 72% | 6% | 14% |
| Online, 5,000 points | 21% | 63% | 6% | 11% |
| Streaming, `max_run_length=1000` | 8% | 71% | 7% | 15% |
| Offline table, 1,000 points | 37% | 49% | 4% | 9% |
| Offline marginals, 1,000 points | 11% | 68% | 7% | 15% |

The fit gives a larger arithmetic share than the samples do (31% to 34% against
21% at 5,000 points). The slope counts everything that grows with the state, and
the samples count only the loop bodies. Treat the two as a range.

`lgamma` is the largest single function: 7% of all samples at 5,000 points, a
third of the kernel arithmetic. Its arguments depend only on the run length, not
on the data.

### Operator calls and allocations

PyTorch's profiler counts these per observation, or per data point for the
offline functions.

| Workload | Operator calls | Tensor allocations | Allocated |
|---|---|---|---|
| Online, 1,000 points | 182 | 85 | 110 KiB |
| Streaming at the bound of 1,000 | 213 | 100 | 227 KiB |
| Offline table, 1,000 points | 125 | 66 | 447 KiB |
| Offline marginals, 1,000 points | 110 | 62 | 149 KiB |

Operator calls include the ones that operators make to each other. The state of
`StudentT` is four arrays, so almost all of these allocations are temporary.

## Offline

For the table at 1,000 points, 50% of the samples are in the backward pass for
`Q` and `P`, 8% in building the transition matrix, and 41% in the rows of `Pcp`.
Arithmetic is an eighth of the backward pass and more than half of the rows of
`Pcp`. Two lines of `_TransitionRows.row` take most of that time. The matrix
product, which runs in MKL, is 12% of all samples, and the `logsumexp` after it
is 14%. The table holds
several `n` by `n` float64 arrays, which explains the 213 MiB at 2,000 points.

For the marginals, 94% of the samples are in the backward pass and 6% in the
forward pass. The backward pass evaluates the likelihood of every segment.

## What a native CPU core can and cannot speed up

The factors below are estimates from the tables, not measurements. They assume
that all overhead disappears and that the arithmetic costs the same as today.

| Workload | Upper bound at today's arithmetic |
|---|---|
| Streaming, `max_run_length=1000` | 6 to 7 times (about 55 to 60 µs of 385 µs is arithmetic) |
| Online, 1,000 points | 8 to 9 times on the recursion |
| Online, 5,000 points | About 3 times on the recursion |
| Offline table, 1,000 points | 2.7 times |
| Offline marginals, 1,000 points | About 9 times |

A native core can remove these costs:

- Dispatch, temporary tensors and the Python loop, if one call handles the whole
  series or if `update` crosses into native code once.
- Part of the arithmetic. A table of the `lgamma` terms by run length would
  replace both calls per step. Python could use the same table, so do not credit
  Rust alone with that gain.

It cannot remove these costs:

- `import torch`, while the Python API returns tensors.
- The exit from native code. To copy a posterior of 1,001 entries takes 1.2 µs
  and `x.item()` takes 0.3 µs here. Both are small against 385 µs.
- The `T + 1` by `T + 1` matrix `R` that `online_changepoint_detection` returns.
  At 5,000 points it is 95 MiB of the 191 MiB. The benchmark's scoring adds the
  other 95 MiB. The final transposition and `argmax` are 8% of the samples.
- The benchmark's own scoring, which is inside the timed call. It is 5% of the
  samples for online at 5,000 points and 1% or less elsewhere.
- The matrix product of the offline table, 12% of its samples. It already runs
  in MKL.

## Limits of this report

- py-spy and PyTorch's profiler ran while other processes used the machine. They
  give shares and counts, not times.
- `peak_rss_increase_bytes` for streaming measures mostly the benchmark, not the
  detector. The worker splits the series into scalar tensors first, and 50,000
  of them take 23 MiB of the 26 MiB. The increase reads 0 for small cases,
  because the warm-up peak hides it.
- Operator counts for online at 5,000 points are not measured. The profiler's
  event log does not fit in this machine's memory.
- Only one machine was measured, and 5-D `MultivariateT` was not profiled.

[`benchmarks/README.md`](../README.md#profiling) has the commands.
