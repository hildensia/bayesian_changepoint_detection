# Benchmarks

These scripts time the detectors across released versions, on the same data
and parameters, and score them on real series. Every published number was
measured. Each result file records its hardware, software versions, and commits.

| Script | What it measures |
|---|---|
| `performance.py` | Time, memory, and detections on synthetic series, for each version |
| `profile_detectors.py` | What limits a detector |
| `tcpd.py` | Detection quality on the Turing Change Point Dataset (TCPD) |
| `rust_backend.py` | `backend="rust"` against `backend="torch"`. Its docstring has the protocol |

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
| `--threads N` | PyTorch's choice | Intra-op threads of torch |

The environment block of a result file records the thread count, and
`threads_pinned` says whether `--threads` set it.

The `v0.4` baseline is the NumPy implementation. It also needs `scipy` and
`decorator`, so run `pip install decorator`. The script exports older versions
with `git archive <tag>`. A shallow clone has no tags, so run `git fetch --tags`
there first.

## Protocol

- **Isolation.** A case is one version, workload, and size. It runs in a new
  Python process whose `PYTHONPATH` points at that version. The driver rejects
  the case if the worker imported another copy of the module.
- **Data.** `workloads.make_data` returns four equal segments with means 0, 2,
  -1, and 1.5 and unit Gaussian noise, in float64, from a fixed seed. In 5-D,
  each mean is that scalar times a fixed unit direction. The true changepoints
  are the three segment starts.
- **Parameters.** Every version gets the parameters in the table below.
- **Input dtype.** float64. Version 1.0.0 gets float32, because its multivariate
  online likelihood fails on float64 input.
- **Timing.** One warm-up call on a 40-point series covers the imports, the
  allocator, and kernel compilation. Up to `--repeats` timed calls on the
  benchmark series follow. Another untimed warm-up call precedes each one, and
  also resets the per-series likelihood cache of 0.4. The worker stops once the
  timed calls exceed the budget. It skips a size whose predicted time for one
  call, a quadratic extrapolation from the previous size, exceeds the budget.
  The report gives the median, and the JSON adds the minimum, the maximum, and
  the number of calls. The worker synchronizes an accelerator before it reads
  the clock. It prepares the data outside the timed region and moves them to
  the device inside it.
- **Load and reruns.** Each case records the load average just before it. On
  Linux, each timed run also records `other_cpu`, the average number of cores
  that other processes kept busy during it. `--rerun FILE` repeats the cases
  whose slowest run took more than `--spread` times the fastest (default 1.25),
  and the cases whose median `other_cpu` exceeds `--other-cpu` (default 0.3
  cores). The new runs replace the old ones even when they are slower, and the
  old runs stay in the file under `superseded`. A rerun stops unless it has a
  clean checkout of the commit, the machine, the library versions, and the
  thread count that the file records. It does not wait for the machine to be
  idle.
- **Import time.** Before each case, a separate new process times
  `import bayesian_changepoint_detection`, and `import torch` within it. The
  operating system usually has the files in its cache already.
- **Streaming latency.** The worker reads the clock after each observation. One
  latency covers `update`, the read of `map_run_length`, and the loop itself.
  Each run gives its p50, p95, p99, and maximum in microseconds, and its
  observations per second. The first 1,000 observations are cheaper than the
  rest, because `max_run_length` is not reached yet.
- **Memory.** The JSON has the increase of the peak resident set size
  (`ru_maxrss`) of the process over its value after the warm-up. It includes
  allocator slack, so it is only a coarse guide.
- **Detection quality.** Every timed call is scored against the true
  changepoints with the F1 of van den Burg and Williams (2020). The margin is
  5 observations, and each true change is matched at most once. Offline
  detections are the peaks of runs where the marginal changepoint probability
  exceeds 0.5. Online detections are forward moves of the start implied by the
  MAP run length, at least 5 observations apart. The same code scores every
  version. This score is a sanity check on a synthetic series. The quality
  benchmark is [TCPD](#detection-quality-on-real-data-tcpd).

| Workload | Likelihood | Hazard or prior |
|---|---|---|
| Offline | `StudentT`, or `MultivariateT(dims=5)`, with its defaults | `const_prior(p = 1 / (n + 1))`, and each version's default `truncate` (-40 up to 1.1.0, exact since) |
| Marginals | The 1-D offline case, through `offline_changepoint_marginals` | The same |
| Online | `StudentT(alpha=0.1, beta=0.1, kappa=1, mu=0)`, or `MultivariateT(dims=5)` | `constant_hazard(n / 4)` |
| Streaming | The same `StudentT` | `constant_hazard(250)`, and `OnlineChangepointDetector` with `max_run_length=1000` |

The streaming series is longer. Its segments have 250 points, and their means
cycle through the four above. `max_run_length` must exceed the segment length,
because the bound conditions the posterior on segments no longer than it. A
first run with 2,500-point segments and a bound of 500 forced a changepoint
every 500 observations (F1 near 0).

## Caveats

- Compare timings only within one result file. They depend on the machine, its
  load, the torch build, and the thread count.
- The timings compare what each version computes by default, not identical
  arithmetic. The offline `StudentT` likelihood of 0.4 and 1.0.0 scored each
  point under the posterior of the whole segment, which is an approximation.
  From 1.1.0 it is the exact marginal likelihood.
- The online detector of 1.0.0 crashes on a machine with MPS, even with
  `device="cpu"`. The worker hides MPS from 1.0.0 to time its CPU path, and the
  report says so.
- The multivariate online likelihood of 0.4 fails with a `NameError`, because it
  uses `islice` without importing it. The report shows it as an error.

## Results

Result files are in [`results/`](results/).

| File | Contents |
|---|---|
| `2026-11-05-apple-m1-cpu.json` | The 1.2.2 column of the speed table in [`docs/performance.md`](../docs/performance.md) |
| `2026-09-23-apple-m1-cpu.json` | The older versions in that table |
| `2026-12-18-intel-i5-5257u-cpu.json` | The same suite on the 1.3.0 code, on an Intel i5-5257U. It is another machine, so it is not a column of that table and its times are not comparable with it. The code is `master` at 4151159 with the version bump uncommitted, hence `-dirty` |
| `2026-12-20-intel-i5-5257u-cpu.json` | The 1.3.1 code against `v1.3.0` in one run on the same Intel machine. `current` is the release branch with the version bump committed |
| `2026-12-29-intel-i5-5257u-cpu-1-thread.json`, `2026-12-29-intel-i5-5257u-cpu-default-threads.json` | A newer run of the 1.3.1 code on that machine, with 1 and 2 threads. It is the baseline for the Rust backend |
| [`2026-12-29-intel-i5-5257u-profile.md`](results/2026-12-29-intel-i5-5257u-profile.md) | What limits each workload in that baseline |
| [`2026-12-29-intel-i5-5257u-rust-backend.md`](results/2026-12-29-intel-i5-5257u-rust-backend.md) | `backend="rust"` against `backend="torch"` |
| [`2026-11-05-titan-xp-cuda.md`](results/2026-11-05-titan-xp-cuda.md) | The CUDA table in [`docs/devices.md`](../docs/devices.md) |
| `2026-09-23-tcpd.json`, `2026-12-18-tcpd.json` | The [TCPD](#detection-quality-on-real-data-tcpd) scores |

## Profiling

`profile_detectors.py` shows what limits a detector. A profiler slows the
detector down, so never publish a time from a profiled run. The commands below
made the report
[`2026-12-29-intel-i5-5257u-profile.md`](results/2026-12-29-intel-i5-5257u-profile.md).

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

For a flame graph, replace `-f raw -o online.folded` with `-o online.svg`. The
functions to look inside for the other workloads are
`OnlineChangepointDetector.update`, `offline_changepoint_detection`, and
`offline_changepoint_marginals`.

## Detection quality on real data (TCPD)

`benchmarks/tcpd.py` scores the detectors on the Turing Change Point Dataset
(van den Burg and Williams, 2020). Five annotators marked the changepoints of
each real series independently. The scores are TCPDBench's F1 (margin 5) and
covering metrics against all annotators. `metrics.py` is a port of the
TCPDBench code, with TCPDBench's own examples as tests.

The script follows TCPDBench's protocol: standardized series, the BOCPD defaults
`lambda = 100` and `a = b = k = 1`, and the same oracle grid of 500 settings.
The table puts the result next to TCPDBench's published BOCPD scores on the
same series.

```bash
python benchmarks/tcpd.py                 # default settings, about 15 s
python benchmarks/tcpd.py --oracle        # plus the grid, about an hour
python benchmarks/tcpd.py --report benchmarks/results/2026-09-23-tcpd.json
```

The script downloads the 32 series that TCPD redistributes from a pinned TCPD
commit, checks them against TCPD's checksums, and caches them in
`benchmarks/.cache/`. The repository has no copy of the series, because several
carry their own licenses. Two kinds of series are not used:

- The ten that TCPD can only rebuild from third-party sources.
- `uk_coal_employ`, which has missing values. TCPDBench's BOCPD has no result
  for it either.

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

The table shows three things:

- The online model agrees with an independent implementation on real data. With
  TCPDBench's default settings, its MAP segmentation gives the same F1 as
  TCPDBench's BOCPD on 27 of the 31 series that both score, which are the 30 in
  the table plus the 2-D `run_log`. The table's averages differ by at most 0.003
  (0.0030 for the tuned F1), with default and with tuned settings.
- The offline detector, with no tuning, beats default BOCPD on both metrics.
- The filtered readout reports changes as the data arrive. On whole-series
  segmentation, it scores below the baseline of no changepoints. Without
  hindsight, trends and slow drifts
  restart the run length repeatedly. For a finished series, use
  `viterbi_changepoints` or the offline detector.

The oracle rows use the best setting per series and metric, chosen on the
evaluation data itself. They are an upper bound, not an achievable score.

The offline detector is scored twice. One score reads the marginal changepoint
probability from the changepoint table (`exp(Pcp).sum(0)`), and the other reads
it from `offline_changepoint_marginals`. The two are the same posterior
quantity, and the report lists both per series so that a difference would show.
`results/2026-12-18-tcpd.json` covers the 31 series that the detector runs on,
with `MultivariateT` for `run_log`:

- The probabilities differ by at most 3.2e-12.
- The changepoints, F1, and cover are the same on all 31 series.
- The offline pass over the 31 series took 4.6 s by the table and 2.2 s by the
  marginals, in one run on an Intel i5-5257U. The series are short, 15 to 816
  points, where the table costs least.

## Reference

van den Burg, G. J. J., and Williams, C. K. I. (2020). An evaluation of
change point detection algorithms. arXiv:2003.06222.
