# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `backend="auto"` on `online_changepoint_detection`, `viterbi_changepoints`,
  `offline_changepoint_detection`, `offline_changepoint_marginals` and
  `OnlineChangepointDetector`. It runs Rust if the extension is installed and
  supports the call, and Torch otherwise: for a subclass of a likelihood, a
  device other than the CPU, a finite `truncate`, offline data or likelihood
  parameters that require a gradient, and a likelihood parameter of a shape
  that only Torch takes. The library chooses
  from the arguments, before it computes anything. An error that Rust raises
  for invalid input reaches the caller, and Torch does not run after it. The
  default is still `"torch"`, and `"torch"` and `"rust"` return what they did.
  Results with `"auto"` can differ between an install with the extension and
  one without, as the `backend` Notes of each function list.
- `resolve_backend(data, likelihood_model, truncate, device)` returns the
  backend that `"auto"` chooses for a call, `"rust"` or `"torch"`. The
  attribute `backend` of an `OnlineChangepointDetector` created with `"auto"`
  holds the same answer.
- `backend="rust"` on the offline functions raises `ValueError` for a
  likelihood parameter that requires a gradient, as it does for such data.
  It read the value and returned a result without a gradient before.
- `bcpd` is a second import name of the Python package. `import bcpd` gives
  the package `bayesian_changepoint_detection` itself, and `bcpd.<submodule>`
  is the same module object as `bayesian_changepoint_detection.<submodule>`.
  Neither name warns. The wheel and the sdist ship both, with type stubs for
  `bcpd`. The Rust crate of the same name is a different thing.
- `viterbi_changepoints` takes `backend="rust"` (experimental), with the
  four classes of `online_likelihoods` and any hazard function, on the CPU.
  It was the last detector function on Torch only. The two backends return
  the same path on the benchmark series, and break a tie the same way, in
  favor of the smallest run length. Rust keeps its scores and the statistics
  of the likelihood in float64, in `O(T)` memory, and subtracts the largest
  log density of each observation before it adds it to the scores. Torch
  keeps float32 scores in two tables of `(T + 1)^2` entries, and can lose
  the logarithm of the hazard where the log densities are large. Rust raises
  `ValueError` for an observation that no run length can score and for a
  hazard outside `[0, 1]`, where Torch returns a path. In `bcpd`, the
  functions are `viterbi_changepoints` and `viterbi_changepoints_with`, and
  the result is `MapRunLengths`. The tests compare the path with an
  enumeration of all segmentations, with a float64 NumPy recursion and with
  Torch. Torch results do not change.
- `benchmarks/rust_backend.py` times the workload `viterbi`.
- `backend="rust"` on `online_changepoint_detection` and
  `OnlineChangepointDetector` accepts any hazard function, for example
  `partial(negative_binomial_hazard, k, p)` (experimental). It read only
  `partial(constant_hazard, lam)` before, and still reads that one as a
  number. It calls any other function in Python on all the run lengths at
  once and passes the table of its values to the extension: once for the
  batch function, and for a streaming detector on the first 1,024 run lengths
  and then on at least twice as many when the stream reaches the end of the
  table, up to `max_run_length`. Torch calls the function before every
  observation, so the backends agree for a function whose value at a run
  length depends on nothing else. Rust raises `ValueError` for a hazard
  outside `[0, 1]` or NaN, which Torch does not check. In `bcpd`, `[f64]`
  and `Vec<f64>` implement `Hazard`, the trait gains `run_lengths`, and the
  detector gains `hazard_mut` and `Error::HazardUndefined`. The tests
  compare both detectors with a float64 NumPy recursion and with Torch.
  Torch results do not change.
- `benchmarks/rust_backend.py` times the workloads `online_nb`, `update_nb`
  and `update_many_nb`, with a negative binomial hazard.
- `backend="rust"` on `offline_changepoint_detection` and
  `offline_changepoint_marginals` accepts every class of
  `offline_likelihoods` (experimental). It gains
  `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`, and data of
  shape `[T, D]` for `StudentT`, `NormalKnownVariance` and `Poisson`, which
  sum the log marginals of the dimensions as in Torch. `bcpd` gains
  `SegmentIndependentFeatures` and `SegmentFullCovariance`, the zero-mean
  models of Xuan and Murphy (2007), sections 3.1 and 3.2, with the prior of
  the Python classes, and `PerDimension`. Their tests compare them with the
  chain rule of `scipy` predictives, with exact rational arithmetic at offsets
  up to 1e10, with an enumeration of all segmentations and with Torch. Rust
  takes the scatter of a segment relative to its first observation: next to
  a noisy regime at 1e8 its segment log likelihoods stay within 4.5e-13 nats
  of exact arithmetic. Torch results do not change. "On the Rust backend" in `docs/usage.md` lists the
  differences, and
  `benchmarks/results/2026-12-31-intel-i5-5257u-rust-backend-offline-dimensions.md`
  has the timings.
- `benchmarks/rust_backend.py` times the workloads `offline_independent`,
  `offline_full`, `offline_columns`, `offline_normal_columns` and
  `offline_poisson_columns`, and their `marginals_` counterparts.
  `workloads.make_counts` takes `dims`.
- `backend="rust"` on `offline_changepoint_detection` and
  `offline_changepoint_marginals` accepts
  `offline_likelihoods.NormalKnownVariance` and `offline_likelihoods.Poisson`
  on univariate data (experimental). The crate `bcpd` gains
  `SegmentNormalKnownVariance`, the Normal-Normal marginal likelihood of
  Murphy (2007), eq. 42, and `SegmentPoisson`, the Gamma-Poisson marginal
  likelihood of Gelman et al. (2013), section 2.6. Their tests compare them
  with the chain rule of `scipy` predictives, with exact arithmetic at
  offsets up to 1e10, with an enumeration of all segmentations and with
  Torch. Rust rejects counts that sum to 2^53 or more and priors that are not
  finite, and with a large `alpha0` its Poisson marginal takes the
  differences of large terms without their cancellation (within 9.5e-13 nats
  of 60-digit arithmetic at `alpha0 = 1e6`). Torch results do not change. "On the Rust backend" in
  `docs/usage.md` lists the differences, and
  `benchmarks/results/2026-12-31-intel-i5-5257u-rust-backend-offline-scalar.md`
  has the timings.
- `benchmarks/rust_backend.py` times the workloads `offline_normal`,
  `marginals_normal`, `offline_poisson` and `marginals_poisson`.
- `backend="rust"` on `offline_changepoint_detection` and
  `offline_changepoint_marginals` accepts `offline_likelihoods.MultivariateT`
  (experimental). The crate `bcpd` gains `SegmentMultivariateT`, the Normal-Wishart
  marginal likelihood of Murphy (2007), eq. 266, which Xuan and Murphy (2007)
  use for segments. A row of segments keeps the Cholesky factor of the scale
  matrix and adds one term of rank one per observation, so the model takes no
  prefix sums and its scatter matrix cannot come out indefinite. Its tests
  compare it with `scipy`, with exact rational arithmetic at offsets up to
  1e10, with an enumeration of all segmentations and with Torch. Torch results
  do not change. "On the Rust backend" in `docs/usage.md` lists the
  differences, and
  `benchmarks/results/2026-12-30-intel-i5-5257u-rust-backend-offline-multivariate.md`
  has the timings.
- `benchmarks/rust_backend.py` times the workloads `offline_mv` and
  `marginals_mv`, on 5 dimensions.
- `backend="rust"` on both online detectors accepts
  `online_likelihoods.NormalKnownVariance` and `online_likelihoods.Poisson`
  (experimental). The crate `bcpd` gains `NormalKnownVariance`, the Normal-Normal
  model of Murphy (2007), eq. 20, 24 and 36, and `Poisson`, the Gamma-Poisson
  model with the negative-binomial predictive of Gelman et al. (2013),
  section 2.6. `Poisson` computes its density in float64, and a value that is
  not a count raises `ValueError` and leaves the detector unchanged. Their
  tests compare them with `scipy`, with an enumeration of all segmentations,
  with a float64 recursion at offsets up to 1e10 and with Torch. Torch
  results do not change. The Rust detector now subtracts the largest log
  density of an observation before it adds the hazard, so a prior far from
  the data no longer hides the hazard in float32; the Rust probabilities of
  `StudentT` and `MultivariateT` move by rounding, with the same MAP run
  lengths on the benchmark series. "Rust backend" in `docs/usage.md` lists the
  differences, and
  `benchmarks/results/2026-12-30-intel-i5-5257u-rust-backend-scalar.md` has
  the timings.
- `benchmarks/rust_backend.py` times the workloads `online`, `update` and
  `update_many` with the suffixes `_normal` and `_poisson`, and
  `benchmarks/workloads.py` gains `make_counts`.
- `backend="rust"` on both online detectors accepts
  `online_likelihoods.MultivariateT` (experimental). The crate `bcpd` gains
  `MultivariateT`, the Normal-Wishart model with the multivariate Student-t
  predictive of Murphy (2007), eq. 258. Each run length keeps the Cholesky
  factor of its inverse scale matrix and updates it with plane rotations. Its
  tests compare it with `scipy`, with exact rational arithmetic at offsets up
  to 1e10, with an enumeration of all segmentations and with Torch. Torch
  results do not change. "Rust backend" in `docs/usage.md` lists the
  differences, and
  `benchmarks/results/2026-12-30-intel-i5-5257u-rust-backend-multivariate.md`
  has the timings.
- `benchmarks/rust_backend.py` times the workloads `online_mv`, `update_mv`
  and `update_many_mv`, on 5 dimensions.
- `backend="rust"` on `online_changepoint_detection` and
  `OnlineChangepointDetector` (experimental): the recursion runs in a
  compiled extension module, for `partial(constant_hazard, lam)` with the
  univariate `online_likelihoods.StudentT`, on the CPU. The default stays
  `backend="torch"`. "Rust backend" in `docs/usage.md` says how the backends
  differ, and "Changed" below says how the extension is packaged.
- `backend="rust"` on `offline_changepoint_detection` and
  `offline_changepoint_marginals` (experimental, keyword-only, default
  `"torch"`): the recursions of Fearnhead (2006) run in the extension module,
  in float64 and in log space, for a univariate `offline_likelihoods.StudentT`
  with any prior function, on the CPU. The tables have the same finite
  entries as on Torch, those below `exp(-745)` included, and log values
  differ by at most 2.5e-11 on a benchmark series of 2,000 points. Default
  results do not change. "On the Rust backend" in `docs/usage.md` lists the
  differences, and
  `benchmarks/results/2026-12-29-intel-i5-5257u-rust-backend-offline.md` has the
  timings.
- The crate `bcpd` gains the offline recursions: `offline_changepoint_detection`,
  `offline_changepoint_marginals`, the trait `SegmentLikelihood` with
  `SegmentStudentT`, and `LengthPrior`. Its tests compare them with `scipy`,
  with exact rational sums, with an enumeration of all segmentations and with
  the Torch tables.
- `benchmarks/rust_backend.py` times the workloads `offline` and `marginals`,
  and `--workloads` selects a subset.
- `OnlineChangepointDetector.update_many(data)`, on both backends, processes
  a series and returns the MAP run length after each observation.
- `benchmarks/rust_backend.py` times the two backends in alternating runs. Its
  first results are in
  `benchmarks/results/2026-12-29-intel-i5-5257u-rust-backend.md`.
- `libbcpd/`: a Cargo workspace with the crate `bcpd`, a Rust
  implementation of the online detector (Adams & MacKay 2007) with the
  univariate Student-t likelihood, in `f32` or `f64`. It has the semantics
  of `online_changepoint_detection` and `OnlineChangepointDetector`
  (`max_run_length` included) and runs the recursion in log space. The
  crate is experimental and not published. Its tests compare it with `scipy`, with
  an enumeration of all segmentations, with the NumPy references and with
  the Torch detectors (`libbcpd/README.md`).
- `benchmarks/performance.py` records the import time, the streaming latency
  per observation (p50, p95, p99), the load during each run, and who chose the
  thread count. `--rerun` repeats the cases that other processes disturbed. The
  suite now times `offline_changepoint_marginals`.
- `benchmarks/profile_detectors.py` separates arithmetic from tensor overhead.
  Timings and a profile of 1.3.1 on an Intel i5-5257U are in
  `benchmarks/results/2026-12-29-*`.

### Changed

- The release workflow `cd.yml` publishes the sdist and one wheel per
  platform: Linux x86-64, Linux ARM64, macOS ARM64, and Windows x86-64. It
  calls `ci.yml` on the tagged commit, checks that the five files have the
  version of the tag, and uploads them. A manual run with `target=none`
  builds and checks the files and uploads nothing, and `none` is now the
  default target.
- Internal: the code that imports PyTorch moved to the subpackage
  `bayesian_changepoint_detection/torch/`. The public modules
  (`bayesian_models`, `streaming`, `segments`, `offline_likelihoods`,
  `online_likelihoods`, `priors`, `hazard_functions`, `device` and
  `generate_data`) import their names from it, so every documented import
  path, object, result, pickle and message stays as it was. Three things
  that were never documented differ. A name with a leading underscore is now
  in `bayesian_changepoint_detection.torch.<module>`. A public
  module holds the names in its new `__all__`, and no longer the names that
  the old file imported, such as `torch`, `Optional` or `get_device` in
  `online_likelihoods`. `inspect.getsource`
  does not find a public class, because the class names the public module
  and its code is in the subpackage.
- The examples in `README.md`, `docs/`, the docstrings and `examples/` import
  the library as `import bayesian_changepoint_detection as bcpd` and call
  `bcpd.online_changepoint_detection`, `bcpd.online_likelihoods.StudentT` and
  so on. The API and the runtime messages do not change.
- The Cargo workspace of the Rust core moved from `rust/` to `libbcpd/`. The
  crate `bcp-core` is now `bcpd` in `libbcpd/core`, and `bcp-py` is
  `bcpd-python` in `libbcpd/python`. Rust code that depends on the core
  imports `bcpd` where it imported `bcp_core`. The Python API does not
  change.
- The build backend is Maturin, and the distribution `bayesian-changepoint`
  contains the compiled module of `backend="rust"`, as
  `bayesian_changepoint_detection._native`. Up to 1.3.1 a checkout built it
  as a second distribution, `bayesian-changepoint-rust`, which is gone.
  A wheel is `abi3` for CPython 3.9 and later, one per platform, and no longer
  pure Python. An install from the sdist or from a checkout needs a Rust
  toolchain, 1.85 or later. Torch stays required and stays the default
  backend, and results do not change.
- `numpy>=1.21` is a dependency. `backend="rust"` needs it, and the second
  distribution used to declare it.
- The version lives in `libbcpd/Cargo.toml` under `[workspace.package]`. The
  crates `bcpd` and `bcpd-python` take the version of the Python
  distribution, 1.3.1, where they had 0.1.0.
- A source tree that was never built has no `_native`. `backend="rust"` then
  raises an `ImportError` that says to run `pip install -e .`, and the Torch
  backend works.
- `online_changepoint_detection` and `OnlineChangepointDetector` run the
  recursion of Adams & MacKay (2007) on float32 log probabilities. Up to
  1.3.1 they multiplied float32 probabilities, and a predictive density
  below about `exp(-103)` became 0:
  - When every density of an observation was that small, `R` was zeros from
    that column on, and `get_map_changepoints` reported every later index.
    A jump of 300 noise standard deviations under a confident `StudentT`
    prior does it, and so do counts above 150 under the default `Poisson()`
    and data near 100 under the default `NormalKnownVariance()`.
  - When only some were, the column summed to 1 on the wrong run lengths.
    With one outlier of 25 standard deviations in 300 points, a probability
    was off by 0.996 and the MAP run length was wrong in 149 of 301 columns.

  Results on such series change and now agree with a float64 recursion for
  every online likelihood (`tests/test_online_underflow.py`). Other results
  change by float32 rounding: by at most 1.5e-5 on the benchmark series of
  250 to 5,000 points and 3.1e-6 on the 31 TCPD series, with the same MAP
  run lengths and the same detected changepoints. `R`,
  `run_length_posterior` and the other return values keep their types,
  dtypes and shapes. The step makes more passes over the run lengths, so it
  is slower: on an Intel i5-5257U with one thread, 15% on 1,000 points,
  27% on 5,000, 6% with `MultivariateT(dims=5)` on 1,000, and 22% per
  streaming update with `max_run_length=1000`.
- `online_changepoint_detection` and `OnlineChangepointDetector.update`
  raise `ValueError` when, after an observation, no run length has a finite,
  positive probability, as `backend="rust"` does. They returned zeros or NaN.
  It happens when the squared distance of an observation to the mean
  overflows float32 under every run length, with a prior that is no
  distribution, and with `lam=inf` once the stream is longer than
  `max_run_length`. The streaming detector stays as it was before the call.
  A detector that 1.3.1 pickled after such a column holds zeros and raises
  at every update: create a new one.

### Fixed

- The offline Normal likelihoods of the Torch backend lost digits in a
  segment far from the mean of the series. `StudentT`,
  `NormalKnownVariance`, `MultivariateT`, `IndependentFeaturesLikelihood`
  and `FullCovarianceLikelihood` took the scatter of a segment as a
  difference of prefix sums of the data minus that mean, and the difference
  cancels there. With a noisy regime near 1e8 next to one near 0, their
  segment log likelihoods were off by up to 0.65, 14, 51, 61 and 130 nats
  against exact rational arithmetic. They now take the mean and the scatter
  of the segments with one start from cumulative sums over that row,
  relative to its first observation, and the scatter is a sum of
  non-negative terms (Welford's update). The formulas do not change. On
  those series the classes are now within 4.5e-13 nats, and
  `NormalKnownVariance`, whose values are near 1e16 there, within 6.5e-16
  of the value. The exception is a `MultivariateT` segment that holds both
  regimes: its scale matrix has a condition number near 1e16, and its log
  likelihood is within 1.1e-6 nats, which is 1.3e-9 of the value.
  `MultivariateT` factors a row with QR decompositions where the Cholesky
  factor of the summed scatter has lost digits, which takes about 3 times as
  long for that row. On the benchmark series and the 31 series of TCPD,
  marginal changepoint probabilities move by at most 6.5e-13 and no detected
  changepoint moves. `pdf(data, t, s)` of these classes now costs
  `O(s - t)`, where it cost `O(1)`. The detectors call `pdf_rows`, whose
  cost per row does not change. `MultivariateT` raises `ValueError` for a
  `Psi0` that is not positive definite, where it returned a number without
  meaning, and `pdf` of the five classes raises `ValueError` for a segment
  that ends past the data. The Rust `StudentT` and `NormalKnownVariance`
  take the same moments along a row, and are within 4.5e-13 nats and
  4.9e-16 of the value on those series
  (`tests/test_offline_distant_regimes.py`).
- The offline `Poisson` of the Torch backend lost digits with a large
  `alpha0`: 3.0e-9 nats at `alpha0 = 1e6`. It now takes
  `lgamma(alpha0 + S) - lgamma(alpha0)` and
  `alpha0 log(beta0) - (alpha0 + S) log(beta0 + n)` without their
  cancellation, as the Rust backend does, and is within 9.7e-13 nats of
  60-digit arithmetic there. Other values move by rounding.
- The docstring of `offline_likelihoods.IndependentFeaturesLikelihood` said
  that the features have unknown means. The model is zero-mean, as its
  formula always was.
- `negative_binomial_hazard(k, p, r)` with `p = 1` and `k >= 3` depended on
  the other run lengths of the call. With `p = 1` every segment has length
  `k`, so the hazard is 0 at a run length below `k - 1` and 1 at `k - 1`. A
  short call returned 1 at every run length: its table of segment lengths
  stopped before `k`, and the hazard came out as `0 / 0`. The online
  detectors call the function on run length 0 alone before the first
  observation, so with such a hazard the Torch backend ended a run at its
  first observations, where the Rust backend, which calls the function
  once, did not.
- `negative_binomial_hazard` with `p < 1` and a large `k` depended on the
  call too, by less. The sum of the survival function could stop below the
  mode of the lengths, `(k - 1) / p`: with `k = 100` and `p = 0.05` a call
  on run length 1023 alone returned 4.1e-11, where the hazard is 1.6e-11.
  The largest absolute error found was 1.1e-6. The table is now a chain of
  blocks whose bounds depend on `k` and `p` alone, each summed past the
  mode, so a run length has the same hazard, bit for bit, in every call.

## [1.3.1] — 2026-12-20

### Fixed

- `offline_changepoint_detection` lost every row of `Pcp` after the first
  when a likelihood gave some suffix of the data zero evidence
  (`Q[t] = -inf` for some `0 < t < T - 1`, which needs segments of
  probability exactly 0): the term of the recursion that divides by `Q[t]`
  was evaluated as `-inf - (-inf)`, and the NaN wiped the row and all later
  ones, so `exp(Pcp).sum(0)` came out too small. That term is now left out
  of the sum, as it has no mass. The table is checked entry by entry
  against an enumeration of all segmentations with impossible segments
  (`tests/test_offline_zero_evidence.py`). No built-in likelihood produces
  such a suffix; with them `Q`, `P` and `Pcp` are bitwise unchanged. (#127)

### Changed

- `offline_changepoint_detection` fills the rows of `Pcp` by products with
  the transition matrix of the changepoints (Fearnhead 2006, section 2.1)
  for series of 400 observations or more. Each row is a block-scaled product
  in probability space. A column whose product cannot be shown exact to
  rounding goes back to the log-space sum, so entries below `exp(-745)`
  stay finite and keep their log values. `Q` and `P` are bitwise unchanged.
  `Pcp` has the same finite entries as in 1.3.0, and its log values differ
  by rounding, a few units in the last place of `|Q[0]|` (within 2e-11 on
  standardized data). Shorter series, a series that requires a gradient, and the
  legacy `truncate` rule are bitwise unchanged. The changepoint table is
  checked against an enumeration of all segmentations
  (`tests/test_offline_transition_rows.py`). On 157 real 1,440-point RTT
  windows (Intel i5-5257U, 2 threads) the call takes a third of the CPU
  time for standardized input (median wall time 4.0 s against 12.5 s) and less than
  half for raw input, with identical detections. (#128)

## [1.3.0] — 2026-12-18

### Added

- `offline_changepoint_marginals(data, prior_function, likelihood_model)`
  returns the log posterior probability of a changepoint at each index, the
  quantity `torch.exp(Pcp).sum(0)` reads off the table of
  `offline_changepoint_detection`, without building the `[T, T]` tables `P`
  and `Pcp`. Same model and same posterior (Fearnhead 2006): one backward
  pass for `Q` (eq. 2) and one forward pass over the segments, in log space
  and float64; the derivation is in the docstring. Proven against an
  enumeration of all segmentations with independently computed segment
  likelihoods, for every offline likelihood and three priors
  (`tests/test_offline_marginals.py`); it agrees with `exp(Pcp).sum(0)` to
  1.4e-11 on twenty real 1,440-point series. On those series (Intel
  i5-5257U, 2 threads) it takes 0.46 s against 5.3 s (median; 0.44 to 0.57 s
  against 4.1 to 7.1 s, so the time no longer depends on the data) and 13 MB
  against 103 MB; at 5,760 points 3.1 to 3.6 s against 109 to 204 s and 149 MB
  against 1.5 GB. Memory is about `5 T²` bytes up to 8,192 points and proportional
  to `T` beyond: a 23,770-point series, which `offline_changepoint_detection`
  would need 26 GB for, ran in 97 s within 10 MB. The outputs of
  `offline_changepoint_detection` are unchanged.
- `benchmarks/tcpd.py` scores the offline detector by both readouts of the
  marginal probability (the table and `offline_changepoint_marginals`) and
  reports their difference per series: the same changepoints, F1 and cover on
  31 of 31 TCPD series, probabilities within 3.2e-12, means over the 30
  univariate series 0.739 / 0.664 by either (`benchmarks/results/2026-12-18-tcpd.json`).

### Fixed

Found on the first run of the library on a CUDA GPU (TITAN Xp, torch
2.14.1+cu126); none of these shows on the CPU-only CI.

- `const_prior` returns its tensor on the requested device: `log_p` was
  built on the CPU and expanded over the input, so a CUDA `t` came back on
  the CPU. The detectors pass ints and were unaffected.
- Online `MultivariateT.update_theta` forms the rank-one outer product with
  a broadcast multiply instead of `torch.bmm`. torch 2.14+ routes `bmm` on
  that shape to a Triton kernel on CUDA, which compiles C at run time and
  fails with "Failed to find C compiler" on a machine without one. The
  values are identical (maximum difference 0.0 in the run-length posterior
  on 3 000-point series) and CPU timings are unchanged within noise.
- The three online recursions (`online_changepoint_detection`,
  `viterbi_changepoints`, `OnlineChangepointDetector`) move the hazard's
  output to the detector's device, so a hazard built with its own `device=`
  no longer raises "Expected all tensors to be on the same device" when it
  differs from the likelihood's.
- `negative_binomial_prior` pins its float64 scratch tensors to the CPU, so
  it works under `torch.set_default_device("cuda")`.
- `examples/gpu_acceleration.py` gives each warm-up run its own likelihood
  (online likelihoods are single-use; reusing one crashed the first GPU
  timing with a shape error) and its docstring says what it measures: at
  the example's sizes the GPU is slower than the CPU.
- `test_device_consistency` in `tests/test_integration.py` now carries the
  `gpu` marker, so `pytest -m gpu` includes it.

### Removed

- The `gpu` extra in `pyproject.toml`: it asked for `torch[cuda]`, an extra
  torch does not define, so it installed the default wheel.
  `docs/installation.md` says how to pick a CUDA wheel instead.

### Documentation

- `docs/devices.md` publishes the first CUDA timings (NVIDIA TITAN Xp
  against an Intel i7-8700, torch 2.14.1+cu126; issue #43) and corrects the
  offline peak memory to the measured 48 bytes per `T²`. The full tables are
  in `benchmarks/results/2026-11-05-titan-xp-cuda.md`.
- The README is a short front page. Usage, the FAQ, devices and performance
  live on the documentation site, each topic on one page.

## [1.2.2] — 2026-11-05

### Changed

- `online_changepoint_detection` writes each posterior as a contiguous row
  and transposes that matrix in place. This is about 21% less time at
  5,000 points. `R` changes at float32 rounding level (largest difference
  about 1.3e-6 absolute and 1.1e-5 relative) and no detection moved.
- Online `StudentT.update_theta` keeps one prior column and stacks the
  Normal-Gamma update, instead of allocating a new tensor for each of
  `mu`, `kappa`, `alpha` and `beta` on every observation. The `*0`
  hyperparameters are read once, at the first observation. The run-length
  posterior is unchanged.

## [1.2.1] — 2026-09-23

No code change: the library behaves exactly as 1.2.0.

### Changed

- Removed a maintainer's personal email address from the package metadata,
  `CODE_OF_CONDUCT.md` and `SECURITY.md`; private reports now start with an
  issue asking for a private channel.

## [1.2.0] — 2026-09-23

### Added

- `benchmarks/tcpd.py`: detection quality on the Turing Change Point
  Dataset (van den Burg and Williams, 2020) with TCPDBench's protocol and
  metrics (F1 with margin 5 and covering, against five annotators;
  `benchmarks/metrics.py`, ported from TCPDBench and tested against its
  examples). The series are downloaded from a pinned TCPD commit and
  checked against TCPD's checksums, not copied into the repository. On the
  30 univariate series with a published BOCPD score, the online detector's
  MAP segmentation reproduces TCPDBench's BOCPD (F1 0.694 against 0.696
  with defaults, 0.887 against 0.890 tuned; identical F1 on 27 of the 31
  series both score, which add the 2-D `run_log`), and the offline detector scores higher untuned (F1 0.739, cover
  0.664). Results in `benchmarks/results/2026-09-23-tcpd.json`.

- `benchmarks/performance.py`: reproducible timings of the offline, online
  and streaming detectors against the released versions 0.4 (NumPy), 1.0.0
  and 1.1.0 on the same series and parameters, each case in a fresh process,
  with every run scored against the true changepoints. Protocol in
  `benchmarks/README.md`; the README's performance table comes from
  `benchmarks/results/2026-09-23-apple-m1-cpu.json` (1.2.0 re-measured; the
  older versions from `2026-09-22-apple-m1-cpu.json`). It showed that 1.0.0's
  multivariate online detector misses almost every change (F1 0.04), that
  0.4's multivariate online detector crashes, and that the offline changepoint table is O(T³). CI runs
  the quick suite on the current code so the harness cannot rot.

- `negative_binomial_hazard(k, p, r)` (issue #23): the hazard of negative
  binomial segment lengths, `P(length = r + 1) / P(length >= r + 1)`, the
  online counterpart of `negative_binomial_prior` so both detectors can
  share one prior on segment length. `k = 1` is `constant_hazard(1 / p)`;
  `k > 1` makes short segments unlikely. Checked against
  `scipy.stats.nbinom` and against the offline prior.
- `segment_statistics(data, starts)` and its `SegmentStatistics` result:
  per-segment mean and standard deviation, and for each changepoint the
  change in mean (its direction) and a Welch z-score (issue #42).
- `online_likelihoods.NormalKnownVariance` and
  `offline_likelihoods.NormalKnownVariance` (issue #23): Normal observations
  with a known variance and a conjugate Normal prior on the mean, for mean
  changes at a known noise level (Murphy 2007, section 2). The offline
  marginal is checked against `scipy.stats.multivariate_normal` with the
  joint covariance and against the chain rule; the online predictive against
  `scipy.stats.norm`.
- `online_likelihoods.Poisson` and `offline_likelihoods.Poisson` for count
  data (issue #23): Poisson counts with a conjugate Gamma prior on the rate,
  negative-binomial predictive online, closed-form segment marginal offline
  (Gelman et al., BDA3, section 2.6). Checked against `scipy.stats.nbinom`
  and against the chain-rule product of predictives. The online class
  supports `max_run_length` in `OnlineChangepointDetector`.
- `OnlineChangepointDetector`, the online detector one observation at a
  time for streams of unknown length (issue #13): `update(x)`,
  `run_length_posterior`, `map_run_length`, `changepoint_probability(lag)`.
  `max_run_length` bounds memory and time per observation by dropping run
  lengths above the bound and renormalizing. Checked against the NumPy
  reference with and without the bound, and against
  `online_changepoint_detection`. Online likelihoods gain `prune(n)`, driven
  by a `_run_length_state` class attribute.
- Documentation site built with MkDocs (Material theme, API reference
  generated from the docstrings by mkdocstrings), checked with
  `mkdocs build --strict` in CI. Its pages include sections of the README,
  so the two stay in sync. The `docs` extra now installs MkDocs instead of
  Sphinx, which had no configuration in the repository. Published at
  <https://estcarisimo.github.io/bayesian_changepoint_detection/>.

### Fixed

- The example notebooks run again: `Multivariate_Example.ipynb` imported
  `IndepentFeaturesLikelihood` (a typo for `IndependentFeaturesLikelihood`)
  and applied NumPy functions to tensors; both passed the deprecated
  `truncate`, and `Example_Code.ipynb` still recommended it for speed. Their
  stored outputs (from much older versions) are cleared. CI now runs their
  code cells (`examples/run_notebooks.py`).
- `to_tensor` / `ensure_tensor` keep float64 precision when no `dtype` is
  given: float64 NumPy arrays, Python floats and float64 tensors stay
  float64 (float32 on MPS); integer and boolean input still becomes
  float32. Before, every non-tensor became float32, so a float64 NumPy
  series far from zero was quantized (steps of 8 near 1e8) before the
  detectors' float64 or centered arithmetic could help; offline and online
  results for such input now equal those for the float64 tensor.
  `to_tensor(t)` on a float64 tensor now returns float64 rather than
  downcasting. Complex input keeps a complex dtype, so the detectors reject
  it ("data must be real") instead of silently dropping the imaginary part.
- Online `StudentT`, `MultivariateT` and `NormalKnownVariance` keep their
  float32 state relative to the first observation. For data far from zero
  the state used to cancel: with unit noise at an offset of 1e6 the
  run-length posterior moved by up to 0.84 and three spurious changepoints
  appeared. With float64 input the posterior now matches a float64
  reference to 3e-6 at offsets up to 1e8. `mu` is a read-only property in
  data units; the state that `prune` slices is `_mu_c`.
- Offline likelihoods stay exact for data far from zero (issue #55). The
  prefix sums are now taken on data centered on its mean, and the
  multivariate determinants use the matrix determinant lemma for the
  rank-one mean term. Against exact rational arithmetic the error at a data
  offset of 1e8 drops from 44 nats (`StudentT`, prior mean at the data), 17
  (`MultivariateT`), 16 (`FullCovarianceLikelihood`) and 1.6
  (`IndependentFeaturesLikelihood`) to float64 rounding, out to offsets of
  1e10. Results for ordinary data change only at the level of rounding, and
  run time is unchanged.
- The three detectors validate their input in one place, before any work:
  data must be `[T]` or `[T, D]`, non-empty, real, finite and, when the
  likelihood declares `dims`, have that many components per observation.
  Violations raise `ValueError`. Before, a 0-d tensor raised `IndexError`,
  complex data ran, and offline `MultivariateT(dims=3)` silently accepted
  univariate data or a transposed `[3, T]` tensor (read as three
  observations of dimension T). A `[D, T]` tensor now gets a "pass data.T"
  hint. `[T]` data with a `dims=1` multivariate likelihood is taken as
  `[T, 1]` (the online detector used to fail on it). Valid inputs give the
  same results as before.
- Offline `MultivariateT` no longer overwrites `dims=None` with the first
  series' dimension; an explicit `dims` that disagrees with the data raises
  `ValueError` from `pdf` and `pdf_rows` too.

- `constant_hazard(lam, r)` raises `ValueError` for `lam < 1` and for NaN.
  It used to accept any positive `lam`, so `0 < lam < 1` returned a hazard
  `1 / lam` above 1, which is not a probability and made the online
  detector's growth probabilities negative. `lam >= 1` behaves as before.

### Changed

- The offline changepoint table `Pcp` is up to 19x faster and no longer
  cubic in practice: the part of each row's sum that does not depend on the
  changepoint index is built once, and rows stop once the probability of
  that many changepoints falls below `exp(-1000)` (later rows are left
  `-inf`; their true values are smaller still, and 0 in float64 either
  way). Measured on an Apple M1 (CPU): 1 000 points 2.7 s to 0.53 s, 2 000
  points 20 s to 2.1 s, 4 000 points 158 s to 8.3 s; 5-D `MultivariateT`,
  2 000 points, 22 s to 3.0 s. Same changepoints in every case; computed
  entries agree with a direct evaluation of the recursion to 1e-12, and
  `exp(Pcp)` is unchanged.
- **The default device is the CPU.** `get_device(None)`, and therefore every
  likelihood, prior, hazard and generator built without `device`, now
  returns the CPU; up to 1.1.0 it picked CUDA, then MPS, when present.
  `get_device("auto")` keeps the old choice. `offline_changepoint_detection`
  now follows the likelihood's device when `device` is omitted, as the online
  detectors already did, so naming a device once on the likelihood is enough
  for both. Only where results are computed changes (CPU and accelerator
  results agree to float32 rounding, not bit for bit). On
  the hardware measured (Apple M-series), the CPU was 6-30x faster than MPS
  for the online detector, and the offline detector could not use MPS.
  Users who relied on automatic GPU placement should pass `device="auto"`
  (or `"cuda"`) to the likelihood.
- The test marker `behaviour` is now `behavior` (`pytest -m behavior`), under
  the new rule that the project's identifiers use American English. No
  library names changed; none used British spellings.
- The release workflow uploads from the `pypi` GitHub environment (`testpypi`
  for rehearsals), so each upload is listed under "Deployments" on the
  repository page. Nothing about the published package changes.
- CI measures test coverage on every Python version, fails below 94%, and
  shows the per-module table in the run summary. New tests for the synthetic
  data generators took `generate_data` from 42% to 97% coverage.

## [1.1.0] — 2026-09-22

### Changed (breaking)

- `online_changepoint_detection` now returns `(R, map_run_lengths)`. The second
  value is the most likely run length after each observation (`argmax` of each
  column of `R`, dtype `long`), which is what versions before 1.0 returned as
  `maxes`. Versions 1.0.x returned the un-normalized `R[0, t]` under the name
  `changepoint_probs`; that quantity scales with the data evidence and, once
  normalized, equals the hazard rate at every step under a constant hazard, so
  it could not detect changepoints (#41, #18). Code that thresholded it must
  switch to `get_map_changepoints` or `changepoint_probabilities`.
- `get_map_changepoints(R)` now reports the data indices at which the MAP
  run-length path implies a new segment started. Its `threshold` argument is
  deprecated and ignored (it thresholded `R[0, :]`); a new `min_separation`
  argument merges nearby starts when the posterior flips between them.
- `offline_likelihoods.MultivariateT` default prior: `Psi0` (the
  covariance-side scale, `inv(W)`) is now `dof0 * I`, unit prior covariance,
  the same prior as the online class; it was `I`, `dof0` times tighter (#75).
  Changepoint locations on the multivariate test series are unchanged; a
  spurious 0.33 bump on the 2-D regression series drops to 0.07. Explicit
  `Psi0` arguments are unaffected.
- `online_likelihoods.MultivariateT` default prior: the Wishart scale is now
  `I / dof`, giving unit prior covariance as the documentation always claimed.
  The previous `I` encoded a prior covariance of `I / dof`. Explicit `scale`
  arguments are unaffected.
- `offline_likelihoods.StudentT` gains keyword-only prior hyperparameters
  `alpha0`, `beta0`, `kappa0`, `mu0` (defaults reproduce the previous prior).
- **Distribution renamed to `bayesian-changepoint`** (`pip install
  bayesian-changepoint`). The import name is unchanged:
  `import bayesian_changepoint_detection`. The same project was published as
  `bayescd` up to 0.4 (April 2022) and as `bayesian-changepoint-detection`
  before that (0.2.dev1); both stay frozen at those releases. Earlier drafts
  of this changelog and of the packaging metadata called
  `bayesian-changepoint-detection` an unrelated project; that was wrong, it is
  this project's own older distribution. `__version__` reads the new
  distribution's metadata and falls back to `bayescd` for an older install.
  `setup.py`, `setup.cfg`, `requirements.txt` and `uv.lock` were removed;
  `pyproject.toml` is the single source of metadata (license as an SPDX
  expression with `license-files`, per PEP 639; setuptools >= 77). `numpy` and `scipy`
  moved to the `dev` extra, `matplotlib`/`seaborn`/`numpy` to a new `plot`
  extra; the library itself depends only on `torch`. Python 3.8 dropped.

### Added

- `viterbi_changepoints` and `compute_run_length_posterior` are exported from
  the package. `viterbi_changepoints` is now a vectorized max-product pass
  that returns the most probable run-length path (the MAP segmentation under
  the BOCPD model), verified against an exhaustive search over segmentations;
  it runs in the same time as the forward pass (about 40x faster than
  before on 160 points). The previous version summed over predecessors in the
  changepoint transition, so its path scores were neither the forward pass
  nor Viterbi, and it had no tests. Input validation as for the other
  detectors.
- `changepoint_probabilities(R, lag)`: `P(a new segment started at t)` judged
  `lag` observations later, i.e. `R[lag, t + lag]`, the quantity the original
  notebook plotted as `R[Nw, Nw:]`.
- Offline likelihoods expose `pdf_rows(data, t)`, returning the log marginal
  likelihood of every segment starting at `t` in one vectorized call, and
  `setup(data)` to precompute sufficient statistics.
- Likelihood models can be moved between devices with `.to(device)`.
- ruff for linting and formatting (`[tool.ruff]` in `pyproject.toml`, a
  `lint` CI job, `.pre-commit-config.yaml`); black, isort and flake8 are no
  longer used and `.flake8` is gone. The whole tree was formatted once.
- CI job `examples`: runs every example script headless with the `plot`
  extra installed, so examples cannot drift from the API unnoticed.
- CI workflow (GitHub Actions) running the test suite on Python 3.9–3.13,
  plus a `build` job: sdist and wheel, `twine check --strict`, and a smoke
  test that installs the wheel into a clean environment and runs both
  detectors.
- `AGENTS.md` with repository conventions.
- `CHANGELOG.md` (this file).
- README FAQ: online vs offline, the one-index difference between their
  conventions, data scaling and prior units (#34), sensitivity (#31),
  non-Gaussian data (#36), CPU vs accelerator.
- Test kind markers `math` (checked against an independent reference) and
  `behaviour` (pins current behaviour); every test carries exactly one and
  `tests/conftest.py` fails collection otherwise. `pytest -m math` runs the
  87 tests that would fail if the mathematics were wrong.
- Releases publish to PyPI with Trusted Publishing (OpenID Connect): `cd.yml`
  builds the sdist and wheel, checks the version against the tag, uploads with
  `pypa/gh-action-pypi-publish` and attaches both files to the GitHub release.
  No PyPI token or password is stored in the repository; the 2022
  username/password secrets are no longer used. A manual run of the workflow
  can upload to TestPyPI instead.
- README rewritten: what the library computes, a working install,
  online/offline/multivariate
  examples whose printed outputs are the real ones and which run in the test
  suite, how to read `R`, an API table, the package layout, development
  commands, captured example output, measured performance only, the FAQ,
  and full references. Gone: three installation methods and a
  troubleshooting section, the "Migration from v0.4" section (the old module
  path it showed does not exist), and the remaining unmeasured GPU claims.
- `docs/devices.md`: how the `device` argument is resolved by each detector,
  the MPS-to-CPU fallback of the offline detector, what has been measured,
  how to time your own workload, and the memory footprint of the run-length
  and offline tables. It replaces `docs/gpu_offline_detection_guide.md` and
  `docs/gpu_online_detection_guide.md` (2 500 lines written for the PyTorch
  port and never executed: they unpacked the removed `changepoint_probs`
  output, thresholded it at 0.5, linked to a guide that did not exist, and
  recommended GPUs for series above 1 000 points on the strength of speedups
  nobody had measured; #56). A test executes every Python block under
  `docs/` so the prose cannot drift from the API again.
- `maintainers` in `pyproject.toml` lists both maintainers.
- `CONTRIBUTING.md` (setup, conventions, the `master` rule, releasing) and an
  explicit `.github/dependabot.yml` (GitHub Actions and pip, weekly, grouped;
  pip uses `increase-if-necessary` so lower bounds are not bumped needlessly).
- Community health files: `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1),
  `SECURITY.md`, `CITATION.cff`, `.github/CODEOWNERS`, issue templates and a
  pull request template.

### Fixed

- `offline_changepoint_detection` evaluates the sum over segment ends in
  full; `truncate` now defaults to `-inf` and is deprecated. The legacy
  rule (cut at the first term 40 nats below the running sum, inherited
  from the NumPy original) assumed the terms decay after a peak, but for a
  start inside a segment they dip and then rise to the true end; with
  multivariate likelihoods the cut discarded that dominant term and
  returned changepoint "probabilities" around 1e31 (10-D example with three
  changes: `MultivariateT` and `IndependentFeaturesLikelihood` both). Since
  the segment likelihoods are computed for every end in one vectorized call,
  truncation saved no work either. Univariate results are unchanged.
- Offline recursion (`offline_changepoint_detection`) now indexes the
  segment-length prior correctly (Fearnhead 2006, eq. 2): the first
  changepoint row evaluated `g` at length minus one, the later rows paired
  `g` with the wrong segment length, and the tail term `1 - G` included a
  "length 0" term. None of this was visible with `const_prior`; with the
  geometric and negative binomial priors the changepoint posterior was wrong.
  Verified against an exhaustive enumeration of all segmentations
  (`tests/test_offline_prior_recursion.py`). With `const_prior` the log
  evidence moves by about 0.01 and changepoint locations do not move.
- `geometric_prior` was off by one (`(1-p)^t p` instead of the documented
  `(1-p)^(t-1) p`) and raised at length 0, which made it unusable with the
  offline detector; `negative_binomial_prior` had `p` and `1 - p` swapped, so
  `k = 1` did not reduce to the geometric prior. Both now match
  `scipy.stats.geom` / `scipy.stats.nbinom`; impossible lengths return `-inf`.
- `online_changepoint_detection` raises a `ValueError` for empty input and
  for `NaN`/`Inf` values, like the offline detector and `viterbi_changepoints`;
  it used to return a 1x1 posterior, or a non-finite `R` whose MAP run
  length is 0 at every step.
- `offline_changepoint_detection` raises a `ValueError` for empty input, for
  `NaN`/`Inf` values, and for a length prior whose mass on lengths `1..T-1`
  exceeds 1 (e.g. `const_prior(p=0.25)` on more than five points), instead
  of returning `nan` evidence and all-zero changepoint probabilities.
- Offline `StudentT` now evaluates the exact Normal-Gamma marginal likelihood
  of a segment (Murphy 2007, eqs. 95–97) instead of scoring each point under
  the posterior of the whole segment. Offline detection is 70–150x faster
  (1000 points: about 3 minutes to under 2 seconds on CPU) and recovers
  changepoints the previous code missed (#47).
- The offline recursion runs in float64 (float32 on MPS, with a CPU fallback
  for the recursion itself).
- Online `MultivariateT` now keeps the inverse Wishart scale `T = W^{-1}`
  as its state (`scale_inv`, Murphy 2007 eq. 255) and evaluates the
  predictive through a Cholesky factor of `T`; no matrix is inverted per
  step. The previous update inverted `W + 1e-6 I` and the result back every
  step, and on a shrinking `W` that regularizer compounds: on 2-D standard
  normal data (`numpy.random.default_rng(0)`), after 500 stationary points
  the posterior scale was 7.6% off and the log predictive 0.06 nats off,
  after 3000 points 67% and 1.0 nats (#59). `scale` is still available as a
  property (`inv(scale_inv)`). About 1.5-2x faster in 10-D.
- Online `MultivariateT` predictive used the Wishart scale `W` where `W^{-1}`
  belongs (Murphy 2007, eq. 258), so the predictive covariance shrank with
  every observation and the run-length posterior collapsed to run lengths
  1–3 even on stationary data. Verified against an independent NumPy/scipy
  implementation of the recursion.
- `constant_hazard` returned a tensor on the auto-selected device instead of
  the caller's, and `online_changepoint_detection` did not move the model
  and data to one device; both crashed on machines with MPS or CUDA even with
  `device="cpu"`.
- `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood` produced
  `nan` for univariate input (zero-variance length-one segments).
- `examples/example.py` removed: it still used the pre-1.0 NumPy module
  layout (`offline_changepoint_detection` module, `const_prior(l=...)`) and
  had not run since the PyTorch rewrite; `basic_usage.py` and
  `simple_example.py` cover the same ground.
- `.idea/` (IDE settings) and two example figures were tracked at the
  repository root; removed, and root-level `*.png` is now ignored.
- Root-level `test.py` was never collected by pytest; its tests now live in
  `tests/test_online_detection.py` with the pre-1.0 assertions restored.

## [1.0.0] — 2025-11-06

- PyTorch rewrite of the library (#46). Not published to PyPI.

## [0.4] — 2022-04-05

- Last NumPy release, published to PyPI as `bayescd`. (Earlier releases used
  the distribution name `bayesian-changepoint-detection`.)
