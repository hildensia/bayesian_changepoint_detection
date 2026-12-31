# Benchmarks

`performance.py` times the detectors across released versions on synthetic
series. [`profile_detectors.py`](#profiling) shows what limits a detector, and
[`tcpd.py`](#detection-quality-on-real-data-tcpd) scores detections on real
series. `rust_backend.py` compares `backend="rust"` with `backend="torch"`, and
its docstring has the protocol.

Every published number was measured. Each result file records its hardware,
software versions, and commits.

## Running

Run the commands from the repository root, in an environment with the `dev`
extra.

```bash
python benchmarks/performance.py                     # full suite: current checkout, v1.1.0, v1.0.0, v0.4
python benchmarks/performance.py --versions current  # this checkout only
python benchmarks/performance.py --versions current,origin/master  # a branch against master (any git ref)
python benchmarks/performance.py --suite quick       # a minute; what CI runs (current only)
python benchmarks/performance.py --output benchmarks/results/<date>-<machine>-<device>.json
python benchmarks/performance.py --report benchmarks/results/<file>.json  # tables of a saved run
python benchmarks/performance.py --rerun benchmarks/results/<file>.json   # repeat its noisy cases
```

| Option | Default | Meaning |
|---|---|---|
| `--device` | `cpu` | `cpu`, `mps`, or `cuda`, for the PyTorch versions |
| `--repeats N` | 5 | Most timed calls per case |
| `--budget SECONDS` | 300 | Seconds per case |
| `--threads N` | PyTorch's choice | Intra-op threads of torch. `threads_pinned` in the result file says whether this option set them |
| `--spread X` | 1.25 | `--rerun` repeats a case whose slowest run took more than `X` times the fastest |
| `--other-cpu X` | 0.3 | `--rerun` repeats a case whose median `other_cpu` exceeds `X` cores |

The `v0.4` baseline also needs `scipy` and `decorator` (`pip install decorator`).
The script exports older versions with `git archive <tag>`, so run
`git fetch --tags` first in a shallow clone.

## Protocol

The docstrings of `performance.py`, `_worker.py`, and `workloads.py` have the
details.

- **Isolation.** Each case, which is one version, workload, and size, runs in a
  new Python process. The driver rejects it if the worker imported another copy
  of the module.
- **Data.** `workloads.make_data` returns four equal segments with means 0, 2,
  -1, and 1.5 and unit Gaussian noise, in float64, from a fixed seed. The
  streaming series has 250-point segments whose means cycle through those four.
  Version 1.0.0 gets float32 input, because its multivariate online likelihood
  fails on float64.
- **Timing.** The report gives the median of up to `--repeats` timed calls, and
  the JSON adds the range and the number of calls. The worker makes one warm-up
  call on a 40-point series first, and another untimed one before each timed
  call. It stops once the timed calls exceed the budget. The driver skips a
  size whose time for one call, extrapolated quadratically from the previous
  size, exceeds the budget. The worker synchronizes an accelerator before it
  reads the clock. Moving the data to the device is timed, and preparing them
  is not.
- **Load and reruns.** Each case records the load average. On Linux, each timed
  run also records `other_cpu`, the average number of cores that other
  processes kept busy. `--rerun FILE` repeats the noisy cases. The new runs
  replace the old ones even when they are slower, and the old runs stay in the
  file under `superseded`. A rerun stops unless the checkout is clean and the
  commit, the machine, the library versions, and the thread count match the
  file. It does not wait for an idle machine.
- **Import time.** A new process times `import bayesian_changepoint_detection`,
  and `import torch` within it, usually from the file cache.
- **Streaming latency.** One latency covers `update`, the read of
  `map_run_length`, and the loop. Each run gives its p50, p95, p99, maximum,
  and observations per second. The first 1,000 observations are cheaper,
  because `max_run_length` is not reached yet.
- **Memory.** The JSON has the increase of the peak resident set size
  (`ru_maxrss`) over its value after the first warm-up. It includes allocator
  slack, so it is a coarse guide.
- **Detection quality.** Every timed call is scored against the true segment
  starts with the F1 of van den Burg and Williams (2020), at a margin of 5
  observations. Offline detections are the peaks of runs where the marginal
  changepoint probability exceeds 0.5. Online detections are forward moves of
  the start implied by the MAP run length, at least 5 observations apart. This
  score is a sanity check. The quality benchmark is
  [TCPD](#detection-quality-on-real-data-tcpd).

Every version gets these parameters:

| Workload | Likelihood | Hazard or prior |
|---|---|---|
| Offline | `StudentT`, or `MultivariateT(dims=5)`, with its defaults | `const_prior(p = 1 / (n + 1))`, and each version's default `truncate` (-40 up to 1.1.0, exact since) |
| Marginals | The 1-D offline case, through `offline_changepoint_marginals` | The same |
| Online | `StudentT(alpha=0.1, beta=0.1, kappa=1, mu=0)`, or `MultivariateT(dims=5)` | `constant_hazard(n / 4)` |
| Streaming | The same `StudentT` | `constant_hazard(250)`, and `max_run_length=1000` |

`max_run_length` must exceed the segment length, because the bound conditions
the posterior on segments no longer than it.

## Caveats

- Compare timings only within one result file. They depend on the machine, its
  load, the torch build, and the thread count.
- The versions do not compute identical arithmetic. The offline `StudentT` of
  0.4 and 1.0.0 scored each point under the posterior of the whole segment, an
  approximation. From 1.1.0 it is the exact marginal likelihood.
- The online detector of 1.0.0 crashes on a machine with MPS, even with
  `device="cpu"`, so the worker hides MPS from it. The multivariate online
  likelihood of 0.4 fails with a `NameError`, and the report shows the error.

## Results

Result files are in [`results/`](results/).

| File | Contents |
|---|---|
| `2026-11-05-apple-m1-cpu.json` | The 1.2.2 column of the speed table in [`docs/performance.md`](../docs/performance.md) |
| `2026-09-23-apple-m1-cpu.json` | The older versions in that table |
| `2026-12-18-intel-i5-5257u-cpu.json` | The same suite on the 1.3.0 code, on an Intel i5-5257U. Its times are not comparable with that table. The code is `master` at 4151159 with the version bump uncommitted, hence `-dirty` |
| `2026-12-20-intel-i5-5257u-cpu.json` | The 1.3.1 code against `v1.3.0` in one run on that Intel machine. `current` is the release branch with the version bump committed |
| `2026-12-29-intel-i5-5257u-cpu-1-thread.json`, `2026-12-29-intel-i5-5257u-cpu-default-threads.json` | A newer run of the 1.3.1 code on that machine, with 1 and 2 threads. It is the baseline for the Rust backend |
| [`2026-12-29-intel-i5-5257u-profile.md`](results/2026-12-29-intel-i5-5257u-profile.md) | What limits each workload in that baseline |
| [`2026-12-29-intel-i5-5257u-rust-backend.md`](results/2026-12-29-intel-i5-5257u-rust-backend.md), [`2026-12-29-intel-i5-5257u-rust-backend-offline.md`](results/2026-12-29-intel-i5-5257u-rust-backend-offline.md) | `backend="rust"` against `backend="torch"`, online and offline, with `rust_backend.py` |
| [`2026-12-30-intel-i5-5257u-rust-backend-multivariate.md`](results/2026-12-30-intel-i5-5257u-rust-backend-multivariate.md) | The same for the online `MultivariateT` on 5 dimensions |
| [`2026-12-30-intel-i5-5257u-rust-backend-offline-multivariate.md`](results/2026-12-30-intel-i5-5257u-rust-backend-offline-multivariate.md) | The same for the offline `MultivariateT` on 5 dimensions |
| [`2026-12-30-intel-i5-5257u-rust-backend-scalar.md`](results/2026-12-30-intel-i5-5257u-rust-backend-scalar.md) | The same for the online `NormalKnownVariance` and `Poisson` |
| [`2026-12-31-intel-i5-5257u-rust-backend-offline-scalar.md`](results/2026-12-31-intel-i5-5257u-rust-backend-offline-scalar.md) | The same for the offline `NormalKnownVariance` and `Poisson` |
| [`2026-12-31-intel-i5-5257u-rust-backend-offline-dimensions.md`](results/2026-12-31-intel-i5-5257u-rust-backend-offline-dimensions.md) | The same for the offline `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`, and for `StudentT`, `NormalKnownVariance` and `Poisson`, all on 5 dimensions |
| [`2026-11-05-titan-xp-cuda.md`](results/2026-11-05-titan-xp-cuda.md) | The CUDA table in [`docs/devices.md`](../docs/devices.md) |

## Profiling

`profile_detectors.py` shows what limits a detector. A profiler slows the
detector down, so never publish a time from a profiled run. These commands made
the [profile report](results/2026-12-29-intel-i5-5257u-profile.md).

Fit the time of a step against the run lengths held, with no profiler attached:

```bash
python benchmarks/profile_detectors.py steps --workload online --n 5000
python benchmarks/profile_detectors.py steps --workload streaming --n 5000 --max-run-length 1000
python benchmarks/profile_detectors.py steps --workload streaming --n 5000 --max-run-length 1
```

Count operator calls and tensor allocations with PyTorch's profiler. Its event
log took 1.9 GB of memory for 3,000 observations, so keep `--n` near 1,000:

```bash
python benchmarks/profile_detectors.py ops --workload online --n 1000
python benchmarks/profile_detectors.py ops --workload streaming --n 200
```

Sample one benchmark case with [py-spy](https://github.com/benfred/py-spy)
(`pip install py-spy`). Then sort the samples into kernel arithmetic,
allocation, tensor overhead, and Python:

```bash
py-spy record --native -r 200 -f raw -o online.folded -- python benchmarks/_worker.py '{"version": "current", "workload": "online", "dims": 1, "n": 1000, "repeats": 20, "threads": 1}'
python benchmarks/profile_detectors.py stacks online.folded --within online_changepoint_detection
```

For a flame graph, replace `-f raw -o online.folded` with `-o online.svg`. For
the other workloads, look inside `OnlineChangepointDetector.update`,
`offline_changepoint_detection`, or `offline_changepoint_marginals`.

## Detection quality on real data (TCPD)

`benchmarks/tcpd.py` scores the detectors on the Turing Change Point Dataset
(van den Burg and Williams, 2020,
[arXiv:2003.06222](https://arxiv.org/abs/2003.06222)). Five annotators marked
the changepoints of each real series independently. The scores are TCPDBench's
F1 (margin 5) and covering metrics against all annotators, ported in
`metrics.py`. The script follows TCPDBench's protocol: standardized series, the
BOCPD defaults `lambda = 100` and `a = b = k = 1`, and the same oracle grid of
500 settings. Its docstring has the full protocol.

```bash
python benchmarks/tcpd.py                 # default settings, about 15 s
python benchmarks/tcpd.py --oracle        # plus the grid, about an hour
python benchmarks/tcpd.py --report benchmarks/results/2026-09-23-tcpd.json
```

The script downloads the 32 series that TCPD redistributes and caches them in
`benchmarks/.cache/`. It skips `uk_coal_employ`, which has missing values and
no TCPDBench BOCPD result.

The table has the mean over the 30 univariate series with a TCPDBench BOCPD
score, from [`results/2026-09-23-tcpd.json`](results/2026-09-23-tcpd.json).

| method | F1 | cover |
|---|---|---|
| no changepoints (TCPDBench's `zero` baseline) | 0.668 | 0.575 |
| TCPDBench BOCPD (R package `ocp`), default | 0.696 | 0.636 |
| this library, online, MAP segmentation (`viterbi_changepoints`), default | 0.694 | 0.637 |
| this library, online, filtered MAP run length (`get_map_changepoints`), default | 0.571 | 0.566 |
| this library, offline (`StudentT`, `const_prior(1/(n+1))`), default | **0.739** | **0.664** |
| the same, probability read by `offline_changepoint_marginals` ([`results/2026-12-18-tcpd.json`](results/2026-12-18-tcpd.json)) | **0.739** | **0.664** |
| TCPDBench BOCPD, oracle (best of 500 settings per series) | 0.890 | 0.789 |
| this library, online, MAP segmentation, oracle | 0.887 | 0.791 |

[Performance](../docs/performance.md#accuracy-on-real-series) says what the
default rows mean for a user. Three points concern the benchmark itself:

- The online model agrees with an independent implementation. With TCPDBench's
  default settings, its MAP segmentation gives the same F1 as TCPDBench's BOCPD
  on 27 of the 31 series that both score, which are the 30 in the table plus
  the 2-D `run_log`. The table's averages differ by at most 0.003 (0.0030 for
  the tuned F1), with default and with tuned settings.
- The oracle rows use the best setting per series and metric, chosen on the
  evaluation data itself. They are an upper bound, not an achievable score.
- The offline detector is scored twice, from the changepoint table
  (`exp(Pcp).sum(0)`) and from `offline_changepoint_marginals`. On the 31
  series, with `MultivariateT` for `run_log`, the probabilities differ by at
  most 3.2e-12, and the changepoints, F1, and cover are the same. The pass took
  4.6 s by the table and 2.2 s by the marginals, in one run on an Intel
  i5-5257U. The table costs least on such short series, 15 to 816 points.
