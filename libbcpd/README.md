# Rust core

`libbcpd/` is a Cargo workspace with two crates. Both are experimental, and
neither is published on crates.io.

- `bcpd` computes Bayesian changepoint detection. The online recursion
  (Adams and MacKay 2007) has the semantics of the Python detectors
  `online_changepoint_detection` and `OnlineChangepointDetector`, with four
  likelihoods: a univariate and a multivariate Student-t, a Normal with known
  variance, and a Poisson. `viterbi_changepoints` returns the most probable
  sequence of run lengths under the same model, as the Python function of
  that name does. The offline recursions
  (Fearnhead 2006) have the semantics of `offline_changepoint_detection` and
  `offline_changepoint_marginals`, with the same four likelihoods and the two
  models of Xuan and Murphy (2007) whose prior scale comes from the segment.
- `bcpd-python` wraps `bcpd` for Python, with PyO3 and rust-numpy. Maturin
  builds it into `bayesian_changepoint_detection._native`, the extension
  module behind `backend="rust"`. `backend="auto"` runs a call in the
  module if the module supports the call, and in Torch otherwise.

Another Rust project can depend on `bcpd` directly. Its one dependency is
`libm`, for the log-gamma function that `std` does not have.

## Build the Python extension

Install a [Rust toolchain](https://rustup.rs), 1.85 or later. Then run this
command from the repository root:

```bash
pip install -e .
```

`pip` downloads Maturin, builds with optimization and puts the module in
`bayesian_changepoint_detection/`. If you call Maturin yourself, pass
`--release`, because `maturin develop` builds without optimization by
default. `bayesian_changepoint_detection._native.BUILD_PROFILE` says which
build you have.

The module uses the stable ABI of CPython (`abi3`), so one build loads on
CPython 3.9 and later. A free-threaded CPython cannot load it. [What CI checks](#what-ci-checks)
lists the platforms where the build is tested.

Build again and run the Python suite after a change to either crate:

```bash
pip install -e . && pytest
```

[`docs/usage.md`](../docs/usage.md#rust-backend-experimental) describes the
Python side.

## The extension module

The module has four functions and one class. The Python package that holds
it is their only intended caller.

- `online_changepoint_detection(data, out, lam, likelihood)` writes the
  run-length matrix to `out` and returns the MAP run lengths. `data` has one
  row per observation. The caller allocates `out`, so a series too long for
  memory raises the same error as in Torch.
- `OnlineDetector(lam, likelihood, max_run_length=None)` has `update(x)`,
  `update_many(data)`, `run_length_posterior()`, `t` and `map_run_length`.
  `update` takes a float or a vector of the model's dimension.
- `viterbi_changepoints(data, lam, likelihood)` returns the run length on
  the most probable path after each prefix of the series, and the log
  probability of that path.
- `likelihood` is a tuple that starts with the model's name:
  `("student_t", alpha, beta, kappa, mu)`,
  `("normal_known_variance", variance, mu, prior_variance)`,
  `("poisson", alpha, beta)`, or
  `("multivariate_t", dof, kappa, mu, scale_inv)` with `mu` as a list and
  `scale_inv` as a list in row-major order. Another name raises `ValueError`.
- `offline_changepoint_detection(data, log_prior, q, p, pcp, likelihood)`
  writes the tables `Q`, `P` and `Pcp` to `q`, `p` and `pcp`, which the caller
  allocates. `data` has one row per observation. `log_prior[l - 1]` is the log
  prior mass of segment length `l`. The Python package evaluates its
  `prior_function` once per length to fill it, so every prior that Torch
  accepts works.
- `offline_changepoint_marginals(data, log_prior, likelihood)` returns the log
  marginal probability of a changepoint at each position.
- The `likelihood` of the offline functions is the same kind of tuple, with
  the parameters of the offline classes:
  `("student_t", alpha0, beta0, kappa0, mu0)`,
  `("normal_known_variance", variance, mu0, prior_variance)`,
  `("poisson", alpha0, beta0)`,
  `("multivariate_t", dof0, kappa0, mu0, Psi0)`, `("independent_features",)`
  or `("full_covariance",)`. The first three give every dimension of the
  series the same prior and sum the log marginals of the dimensions.

The online state is `f32`, as in Torch. The offline functions and
`viterbi_changepoints` are `f64`.
The module reads a contiguous float64 array in place and copies any other
layout once. Native loops release the GIL. The online loops take it back every
256 observations, and the offline loops and `viterbi_changepoints` every 64
rows or observations, so Ctrl-C works during a long call. Do not write to the
input array from another thread during a call.

### Names

- `bcpd` stands for Bayesian changepoint detection. The directory is
  `libbcpd` and the crate is `bcpd`, because Cargo prefixes the library
  artifact of a crate with `lib`: a crate named `libbcpd` would build
  `liblibbcpd.rlib`.
- The underscore of the extension module `_native` marks it as private.
- A short name such as `bcp` could be confused with the R package `bcp`,
  which implements another algorithm.

## Use the Rust crate

```rust
use bcpd::{map_changepoints, online_changepoint_detection, ConstantHazard, OnlineDetector, StudentT};

// The whole series: the run-length matrix R and the MAP run lengths.
let hazard = ConstantHazard::new(250.0)?;
let likelihood = StudentT::<f64>::new(0.1, 0.01, 1.0, 0.0)?; // alpha, beta, kappa, mu
let result = online_changepoint_detection(&data, hazard, likelihood, None)?;
let posterior_after_10 = result.column(10); // R[.., 10]
let changepoints = map_changepoints(result.map_run_lengths(), 0);

// One observation at a time, with run lengths 0..=500 only. The detector
// allocates its 501 entries per buffer here, and update allocates nothing.
let likelihood = StudentT::<f32>::new(0.1, 0.01, 1.0, 0.0)?;
let mut detector = OnlineDetector::new(hazard, likelihood, Some(500))?;
for x in &data {
	let posterior = detector.update(x)?;
}
```

`Hazard` and `Likelihood` are traits. The hazards are `ConstantHazard` and a
table of probabilities, `[f64]` or `Vec<f64>`, whose entry `r` is the hazard
at run length `r`. A series of `n` observations reads `n` entries, and a
detector with `max_run_length = k` reads `k + 1`. An update that needs an
entry past the end fails with `Error::HazardUndefined`, and
`OnlineDetector::hazard_mut` reaches a `Vec<f64>` to extend it. The Python
package evaluates every hazard function but `constant_hazard` into such a
table.
The likelihoods are `StudentT`, `NormalKnownVariance` and `Poisson`, whose
observation is an `f64`, and `MultivariateT`, whose observation is a `[f64]`
of the model's dimension:

```rust
// dof, kappa, mu, and scale_inv in row-major order.
let likelihood = MultivariateT::<f32>::new(2.0, 1.0, &[0.0, 0.0], &[1.0, 0.0, 0.0, 1.0])?;
let result = online_changepoint_detection(rows.chunks_exact(2), hazard, likelihood, None)?;
```

The state type is `f32` or `f64`. Observations and prior parameters are
`f64` in both cases. `cargo doc --open` has the
full reference, and the crate documentation names the data shapes.

`viterbi_changepoints` takes the same series, hazard and likelihood, and
returns the most probable sequence of run lengths:

```rust
use bcpd::viterbi_changepoints;

let likelihood = StudentT::<f64>::new(0.1, 0.01, 1.0, 0.0)?;
let path = viterbi_changepoints(&data, hazard, likelihood)?;
let run_length_after_10 = path.run_lengths()[10];
let starts = path.changepoints(); // where the run length is 0
let log_probability = path.log_probability(); // of the path and the series
```

The offline functions take a `SegmentLikelihood` and a `LengthPrior`. The
trait has seven implementations. `SegmentStudentT`,
`SegmentNormalKnownVariance` and `SegmentPoisson` take a univariate series and
the prior parameters of their online counterparts, in the same order.
`PerDimension` holds one of these three per dimension of a multivariate
series and sums their log marginals. The constructor of
`SegmentMultivariateT` takes the observations one after the other with `dof`,
`kappa`, `mu` and the scale matrix by rows. `SegmentIndependentFeatures` and
`SegmentFullCovariance` take the observations one after the other and the
number of dimensions.

```rust
use bcpd::{offline_changepoint_detection, offline_changepoint_marginals, LengthPrior, SegmentStudentT};

let likelihood = SegmentStudentT::new(&data, 1.0, 1.0, 1.0, 0.0)?; // alpha, beta, kappa, mu
let prior = LengthPrior::constant(1.0 / (data.len() as f64 + 1.0), data.len())?;

// One log probability per position between two observations, in O(n) memory.
let log_marginals = offline_changepoint_marginals(&likelihood, &prior)?;

// Q, P and Pcp of the Python function, in row-major order.
let tables = offline_changepoint_detection(&likelihood, &prior)?;
let log_evidence = tables.log_evidence()[0];
```

`LengthPrior::from_log_mass` takes any prior as a table of `ln g(l)`.

## What matches the Python detectors

- Column `t` of `R` is the posterior after `t` observations. Under a
  constant hazard, run length 0 has the probability of the hazard.
- `max_run_length` drops the longer run lengths after each update and
  renormalizes the rest, as `OnlineChangepointDetector` does.
- `ConstantHazard::new` rejects `lam` below 1 and NaN.
- A hazard outside `[0, 1]` or NaN is `Error::HazardOutOfRange`, when the
  detector first reads that run length. The Python detectors do not check
  it.
- Means are kept relative to the first observation, so data near `1e10`
  keep their changepoints.

`viterbi_changepoints` matches the Python function in these ways:

- Entry `t` of the path is the run length after `t` observations, and a
  changepoint is an index `t >= 1` where it is 0.
- A tie goes to the smallest run length, as `torch.argmax` decides: among the
  run lengths that a changepoint can come from, and among those the path can
  end at.
- The transition after the last observation counts. With a hazard of 1/2 or
  more the path therefore ends with a changepoint at index `n`, where the
  series has no observation.

The offline functions match in these ways:

- `Q`, `P` and `Pcp` have the layout and the index conventions of the Python
  tables. `Pcp` stops at the first row whose total is below `exp(-1000)`.
- The sum over segment ends is exact. There is no `truncate`.
- The same entries are finite, including those below `exp(-745)`, and a suffix
  with zero evidence gives `-inf` and never NaN.
- Data near `1e10` keep their marginal likelihoods. `SegmentStudentT` and
  `SegmentNormalKnownVariance` take prefix sums on the data minus their mean,
  and `SegmentMultivariateT` takes every observation minus the first one of
  its row. A regime far from the mean of the series is under "What differs
  from the Python detectors".
- `SegmentPoisson` takes prefix sums of the raw counts and of the logarithms
  of their factorials, as the Python class does, and the factorials are part
  of the value. Both take `lgamma(alpha + S) - lgamma(alpha)` and
  `alpha ln(beta) - (alpha + S) ln(beta + m)` without the cancellation of a
  large `alpha`. With `alpha0 = 1e6`, over every segment of a series of 60
  counts, the crate is within 9.5e-13 nats of 60-digit arithmetic and the
  Python class within 9.7e-13.
- `SegmentIndependentFeatures`, `SegmentFullCovariance` and the Python
  classes take a row relative to its first observation, and the scatter
  around the mean grows by one non-negative term per observation. On a
  series with level shifts of 300 standard deviations both backends stay
  within 4.5e-11 nats of exact arithmetic. On the three series of
  `tests/test_offline_distant_regimes.py` with a regime at `1e8` next to one
  at 0 both stay within 4.5e-13 nats.
- `SegmentFullCovariance` and the Python class factor `v0 I` plus the
  scatter matrix for every segment, in `O(dims^3)` operations, because the
  prior variance `v0` changes with the segment. `v0` is at least the trace of
  the scatter over the number of values, so the condition number of the sum
  is at most that number plus 1, and the factor exists.

## What differs from the Python detectors

- The Student-t normalizing constant of each run length is computed once,
  in `f64`. Torch computes it in float32 at every step. On the benchmark
  series of 1,000 points, the `f32` state stays within 3.8e-6 of a float64
  recursion and Torch within 1.1e-5. On 5,000 points, the numbers are 2.3e-5
  and 7.2e-5.
- `StudentT::new` rejects a prior with `alpha`, `beta` or `kappa` that is
  not positive and finite. The Python class accepts it, and the Torch
  detectors raise `ValueError` at the first observation whose densities are
  not finite.

`NormalKnownVariance` and `Poisson` differ from the Python classes in these
ways:

- `NormalKnownVariance` computes the posterior variance of each run length
  once, in `f64`, from `1 / (1 / prior_variance + r / variance)`. Torch
  updates it in float32 at every step.
- `Poisson` keeps the shape of each run length and computes the density in
  `f64`, then rounds it to the state type. Torch computes it in float32, as a
  difference of two `lgamma` terms that cancel. The crate takes that
  difference without the cancellation: as the logarithm of the product
  `alpha (alpha + 1) ...` for a count up to 16, and from Stirling's series
  for a shape of 1,000 or more. On a stream of counts with
  rates of 2 to 12 and `max_run_length = 300`, the `f32` state stays within
  1.6e-5 of a float64 recursion and Torch within 2.1e-4.
- `Poisson` rejects an observation that is negative or has a fractional part
  with `Error::NotACount`, and the detector is unchanged. The Python class
  raises `ValueError` for the same values after it rounds them to float32,
  so it takes `16777216.5` as a count.
- `NormalKnownVariance::new` and `Poisson::new` reject a parameter that is
  not finite. The Python classes reject only the ones that are not positive.
  `NormalKnownVariance::new` also rejects a variance whose reciprocal is
  outside the state type, such as `1e-60` with `f32`.

`MultivariateT` differs from the Python class in these ways:

- The state of a run length is the Cholesky factor of the inverse scale
  matrix, and each observation updates it with plane rotations (Gill, Golub,
  Murray and Saunders 1974). Torch keeps the matrix and factors it at every
  step. When the factorization fails, it adds a multiple of the identity, and
  raises `LinAlgError` when that fails too. The crate never needs either.
- `MultivariateT::new` rejects `dof` at or below `dims - 1`, a `kappa` that is
  not positive and finite, a `mu` that is not finite and a `scale_inv` that is
  not positive definite. The Python class accepts them, and Torch raises
  `ValueError` at the first observation for `dof` and `kappa`.
- A run length whose statistics overflow the state type gets probability 0,
  and the rest of the posterior is kept.
- Up to 16 dimensions an `update` with `max_run_length` allocates nothing.
  Above, it allocates its scratch space once per call.
- A detector with `max_run_length` allocates the statistics of up to 65,536
  run lengths when it is created, `4 (dims (dims + 3) / 2 + 1)` bytes each.
  If that fails, the crate returns `Error::OutOfMemory` and Python raises
  `MemoryError`. Torch allocates as the stream grows.

Both run the recursion on logarithms, so a predictive density below the
float32 range keeps its run length (`torch_underflow.txt`). Both also
reject an `update` that cannot produce a finite posterior and leave the
detector unchanged: the crate returns `Error::DegeneratePosterior`, whose
documentation has the two causes, and Torch raises `ValueError`.

`viterbi_changepoints` differs from the Python function in these ways:

- It keeps the scores of one prefix of the series and one predecessor per
  observation, in `O(n)` memory. Torch fills two tables of `(n + 1)^2`
  entries, 12 bytes per entry.
- The extension runs it in `f64`, statistics of the likelihood included.
  Torch keeps both in float32, so its path can differ from the best one
  where two paths are closer than the rounding of its scores.
- It subtracts the largest log density of each observation from all of them,
  as the online recursion does, and keeps the sum of those terms apart for
  the log probability. Torch adds the densities as they are. With
  `NormalKnownVariance`, unit variances and data `1e5` from the prior mean,
  the float32 scores of Torch lose the logarithm of the hazard, and its path
  ends with a changepoint that the best path does not have.
- It returns `Error::DegeneratePosterior` for an observation that no run
  length can score, and `Error::HazardOutOfRange` for a hazard that is no
  probability. Torch returns a path in both cases, with a changepoint at
  every index after such an observation.

The offline functions differ in these ways:

- Every row of `Pcp` after the first is a product with the transition matrix
  of the changepoints, at every series length. Torch takes the products from
  400 observations and the sum of logarithms below. Both keep a product only
  if it exceeds a bound on the mass left out, and evaluate the other columns
  by the sum of logarithms.
- Each block of a row is divided by a power of two, which is exact, and the
  partial sums of the blocks are added with their exponents. Torch divides by
  the largest entry of the block and adds the logarithms of the partial sums.
  `ProductSettings` documents the constants.
- `offline_changepoint_marginals` evaluates the likelihood of every segment
  twice and stores none, so its memory is `O(n)` at every length. It leaves a
  term out of a forward sum if the term is `exp(-50)` times the sum so far,
  which changes a log value by less than `2e-22 n`.
- The transition matrix is stored from its diagonal on. The tables take
  `20 n^2` bytes against `48 n^2` in Torch.
- `SegmentStudentT::new` rejects an invalid prior, and a series whose squared
  distances to its mean overflow `f64`. `LengthPrior::from_log_mass` rejects
  NaN. Torch does not check these inputs: depending on the input it raises a
  math domain error or returns NaN, `inf` or `-inf`.

`SegmentNormalKnownVariance` and `SegmentPoisson` differ from the Python
classes in these ways:

- Both take a univariate series, as `SegmentStudentT` does. The Python
  classes take several dimensions and sum their log marginals. `PerDimension`
  does the same with one model per dimension, and the extension always wraps
  the three models in it. It takes one prior for every dimension, and the
  Python package rejects an `mu0` that is a tensor of several values, which
  the Python classes broadcast. An error that names an
  observation is that of the first such observation over all the dimensions.
- `SegmentNormalKnownVariance::new` rejects a `variance` or a `prior_variance`
  that is infinite, a `prior_variance` whose product with the number of
  observations is infinite, and a `mu` that is not finite. It also rejects a
  series whose squared distances to its mean overflow `f64`. The Python class
  accepts these inputs and returns NaN or `-inf` for the segments they
  affect.
- `SegmentPoisson::new` rejects an `alpha` or a `beta` that is infinite, and
  an `alpha` so large that `alpha ln(1 + n / beta)` is infinite. The Python
  class returns NaN for an infinite prior. From an `alpha0` of about 2.6e305
  its `lgamma(alpha0)` raises `OverflowError`, where the crate returns finite
  values.
- `SegmentPoisson::new` rejects counts that sum to `2^53` or more with
  `Error::CountOverflow`. From there an `f64` does not hold every integer, so
  the count of a segment would not be exact. The Python class accepts them
  and rounds the sums.
- Both backends reject a value that is negative or has a fractional part. The
  error of the crate, `Error::NotACount`, names its position.
- `SegmentStudentT` and `SegmentNormalKnownVariance` take the scatter of a
  segment as a difference of prefix sums of the data minus the mean of the
  series. The difference cancels in a segment far from that mean. The Python
  classes take the scatter relative to the first observation of the segment,
  as `SegmentIndependentFeatures` does. On the series of
  `tests/test_offline_distant_regimes.py` with a noisy regime at `1e8` next
  to one at 0, the crate is off by up to 0.65 nats (`SegmentStudentT`) and
  12 nats (`SegmentNormalKnownVariance`) against exact arithmetic. The
  Python classes are within 1.1e-13 nats and within 4.2e-16 of the value.
- `SegmentPoisson` takes `lgamma(alpha + S) - lgamma(alpha)` from the
  `log_rising` of the online `Poisson`, which multiplies the factors for a
  count up to 16. The Python class takes the difference of two `lgamma`
  values below a shape of 1,000 and Stirling's series from there.
- With counts near `1e10` the terms of the Poisson marginal are near `1e13`
  on both backends. On the segments of `tests/test_offline_large_offsets.py`
  the crate is within 3.3e-12 of the value, relative, and the Python class
  within 3.4e-12.

`SegmentMultivariateT` differs from the Python class in these ways:

- A row holds the Cholesky factor of the prior scale matrix plus the scatter
  of the segment, and each observation adds one term of rank one to it, with
  the plane rotations of the online `MultivariateT`. One segment costs
  `O(dims^2)` operations. The Python class sums the same terms of rank one
  along the row and factors the sum per segment. Where a pivot of that factor
  has lost digits, it factors the row again with QR decompositions that join
  the factors of the terms in `log2(m)` rounds.
- A segment that holds a regime at `1e8` and one at 0 has a scale matrix of
  condition number near `1e16`. On the three such series of
  `tests/test_offline_distant_regimes.py` the crate stays within 1.8e-10 of
  the exact value, relative, and the Python class within 1.3e-9.
- `SegmentMultivariateT::new` rejects `dof` at or below `dims - 1`, a `kappa`
  that is not positive and finite, a `mu` that is not finite and a scale
  matrix whose lower triangle has no Cholesky factor. The Python package
  rejects a matrix that is not symmetric before it calls the crate. The Python
  class checks none of these.
- A segment whose prior mean is so far from the data, in units of the scale
  matrix, that the square of the distance overflows `f64` gets `-inf`.

`SegmentIndependentFeatures` and `SegmentFullCovariance` differ from the
Python classes `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`
in these ways:

- Both constructors reject a series whose squares overflow `f64`, with
  `Error::SquaresOverflow`. The Python classes return `-inf` for every
  segment.

## Run the checks

Run these commands from `libbcpd/`.

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`bcpd-python` needs a Python 3.9 or later on the path to compile. Its tests
are in Python, in `tests/test_rust_*.py`.

`cargo test -- --nocapture` prints every measured difference next to its
tolerance. The largest differences measured when the tolerances were set:

| Reference | Kind | `f64` state | `f32` state |
| --- | --- | --- | --- |
| `scipy.stats.t` log predictive densities | independent math | 3.6e-15 | 5.2e-7 |
| Enumeration of all segmentations | independent math | 2.2e-15 | 7.4e-8 |
| `tests/_reference_bocpd.py`, bounded and unbounded | float64 NumPy | 8.2e-15 | 1.1e-6 |
| Torch detectors, bounded and unbounded | pins Torch (float32) | 4.1e-6 | 2.8e-5 |
| Float64 recursion on the Torch series | float64 NumPy | 4.9e-14 | 2.9e-5 |

`MultivariateT`, online:

| Reference | Kind | `f64` state | `f32` state |
| --- | --- | --- | --- |
| `scipy.stats.multivariate_t` log predictive densities | independent math | 1.4e-14 | 2.7e-6 |
| Exact rational arithmetic at offsets up to `1e10`, log predictive densities | independent math | 2.4e-13 | 8.0e-7 |
| Enumeration of all segmentations | independent math | 1.5e-14 | 2.3e-7 |
| Float64 recursion with `scipy` on the Torch series | float64 NumPy | 9.3e-15 | |
| Torch detectors, bounded and unbounded | pins Torch (float32) | | 5.2e-6 |
| `StudentT` with the same prior, 1 dimension | one formula, two paths | 4.4e-16 | |

`NormalKnownVariance` and `Poisson`, online:

| Reference | Kind | `f64` state | `f32` state |
| --- | --- | --- | --- |
| `scipy.stats.norm` log predictive densities | independent math | 7.8e-16 | 2.7e-7 |
| `scipy.stats.nbinom` log predictive probabilities, counts up to 30 | independent math | 5.5e-14 relative | 5.3e-8 relative |
| The same, counts near 5e4 | independent math | 3.3e-11 relative | 5.7e-8 relative |
| Enumeration of all segmentations, both models | independent math | 8.8e-15 | 7.0e-8 |
| `NormalKnownVariance` at an offset of `1e10` against the same series at 0 | one formula, two inputs | | 3.0e-8 |

The last row has the prior mean at the data. With the prior mean at 0 and the
data at `1e6`, both backends stay within 1.1e-7 of a float64 recursion
(`tests/test_online_large_offsets.py`). The log densities of the short runs
are near `-1e11` there, where two neighboring `f32` values are 8192 apart. The
recursion subtracts the largest log density of each observation before it
adds the logarithm of the hazard, as Torch does, so the hazard is not lost.

Their comparison with Torch and with a float64 recursion on `scipy` densities
is in Python, in `tests/test_rust_scalar_likelihoods.py` and
`tests/test_online_large_offsets.py`.

`viterbi_changepoints`, with the four online likelihoods and three hazards:

| Reference | Kind | `f64` state | `f32` state |
| --- | --- | --- | --- |
| Enumeration of all segmentations, the path | independent math | equal | equal |
| The same, the log probability of the path | independent math | 2.5e-15 relative | 9.8e-8 relative |

Its comparison with Torch and with a float64 NumPy recursion on `scipy`
densities is in Python, in `tests/test_rust_viterbi.py`.

The exact arithmetic row has the prior mean at the data. With the prior mean
at 0, the posterior mean of a run lies between 0 and the data, and the state
type cannot resolve it there. The `f64` state is then within 9.7e-7 at an
offset of `1e10`. The `f32` state, the one Python uses, is within 5.4e-4 at
`1e4`, 0.085 at `1e6`, and off by 4.4 and 6.5 at `1e8` and `1e10`. Set `mu`
near the data when the data are far from 0.

The offline recursions are `f64` only:

| Reference | Kind | Largest difference |
| --- | --- | --- |
| Chain rule of `scipy.stats.t` predictives, segment log marginals | independent math | 2.8e-14 |
| Exact rational sums at offsets up to `1e10`, segment log marginals | independent math | 3.0e-15 relative |
| Enumeration of all segmentations, Student-t, three priors | independent math | 3.6e-15 |
| Chain rule of `scipy.stats.multivariate_t` predictives, segment log marginals | independent math | 4.3e-14 |
| Exact rational arithmetic at offsets up to `1e10`, multivariate segment log marginals | independent math | 5.1e-15 relative |
| Exact rational arithmetic, a regime at `1e8` next to one at 0, multivariate | independent math | 9.1e-11 relative |
| Enumeration of all segmentations, multivariate Student-t, three priors | independent math | 7.1e-15 |
| `SegmentStudentT` with the same prior, 1 dimension | one formula, two paths | 2.1e-14 |
| Chain rule of `scipy.stats.norm` predictives, Normal with known variance | independent math | 2.8e-14 |
| Exact rational sums at offsets up to `1e10`, Normal with known variance | independent math | 8.9e-16 relative |
| Chain rule of `scipy.stats.nbinom` predictives, Poisson | independent math | 2.0e-13 |
| 60-digit arithmetic, Poisson counts at offsets up to `1e10` | independent math | 4.0e-12 relative |
| 60-digit arithmetic, Poisson with `alpha = 1e6` | independent math | 9.1e-13 |
| Enumeration of all segmentations, Normal with known variance and Poisson, three priors | independent math | 1.1e-14 |
| Chain rule of `scipy` predictives of each dimension, the three scalar models on 3 dimensions | independent math | 2.3e-13 |
| Chain rule of `scipy.stats.t` and `scipy.stats.multivariate_t` predictives, independent features and full covariance | independent math | 4.3e-14 |
| Exact rational arithmetic, independent features and full covariance: offsets up to `1e10`, dimensions at `1e8`, `-1e8` and 5, a regime at `1e8` next to one at 0 | independent math | 7.4e-15 relative |
| Enumeration of all segmentations, independent features and full covariance, three priors | independent math | 7.7e-15 |
| `SegmentIndependentFeatures` on 1 dimension against `SegmentFullCovariance` | one formula, two paths | 7.1e-15 |
| Enumeration on tabulated likelihoods, six sets of constants | independent math | 2.5e-14 relative |
| Enumeration in log space, entries below `exp(-745)` | independent math | 4.5e-13 |
| Torch tables, level shifts of 300 standard deviations | pins Torch (float64) | 5.6e-9 |

The Torch tables of the last row in the committed fixture are from version
1.3.1, whose prefix sums lost digits on that series as those of the crate do.
`make_fixtures.py` now writes them from a Torch that does not. Against exact sums, the
segment log likelihoods of both were off by up to 1.6e-8 over a sample of the
table (every 7th start, every 11th end). The Python class is now within
2.3e-12.
The tables of the other five models are compared with Torch in the Python
suite only (`tests/test_rust_offline_backend.py`).

The largest `f32` differences are on `torch_underflow` with the bound, where
dropping the run lengths above it divides by a small retained mass. On the
other series they are 7.9e-6 against Torch and 4.9e-6 against the float64
recursion. On every series the MAP run length of every column and the MAP
changepoints equal those of Torch.

## What CI checks

Every pull request runs these jobs of `.github/workflows/ci.yml`.

| Job | Platform | What runs |
| --- | --- | --- |
| `rust` | Linux x86-64 | `cargo fmt`, `cargo clippy` and `cargo test` on stable Rust |
| `rust-msrv` | Linux x86-64 | `cargo test -p bcpd` and `cargo check -p bcpd-python` on the `rust-version` of `Cargo.toml` |
| `test` | Linux x86-64 | The whole Python suite on an editable install, on Python 3.9 to 3.13 |
| `wheels` | Linux x86-64, Linux ARM64, macOS ARM64, Windows x86-64 | `cargo test -p bcpd`, a release wheel of the distribution, and one run of both backends from that wheel on Python 3.9, outside the checkout |
| `test-wheel` | Linux x86-64 | The whole Python suite against the installed wheel, on Python 3.9 and on 3.13 |
| `test-wheel` | Linux ARM64, macOS ARM64, Windows x86-64 | `pytest -k "rust or docs_code_blocks"` against the installed wheel, on Python 3.13 |
| `build` | Linux x86-64 | The sdist, `cargo test -p bcpd` from the unpacked sdist, a wheel built from the sdist, and one run of both backends from that wheel |

That `-k` expression selects the modules `tests/test_rust_*.py`, the `rust`
case of every test that takes the `backend` fixture, and the code blocks of the
documentation. The Torch-only tests run on Linux x86-64 only.

Windows runs less than the other platforms. The job leaves out
`tests/test_benchmark_performance.py`, because Windows has no `resource`
module. No test checks there that Ctrl-C interrupts a native call, because the
two that do need POSIX timers.

`wheels` uploads one wheel per platform as the workflow artifact
`wheel-<platform>`. No job of CI publishes a wheel. The `CD` workflow
(`.github/workflows/cd.yml`) calls CI when a GitHub release is created, and
uploads these wheels and the sdist of `build` to PyPI. "Releasing" in
`CONTRIBUTING.md` has the steps. The Linux wheels are built in the
`manylinux2014` container, so they need glibc 2.17 or later.

CI does not check macOS on Intel, Windows on ARM64, or Linux with musl, and a
release has no wheel for them. `pip` builds the sdist there, where Torch has
a wheel for the platform.

## Regenerate the fixtures

`cargo test` reads reference results from `core/tests/fixtures/`. Write them
again from the repository root after a change to a reference:

```bash
PYTHONPATH=. python libbcpd/tools/make_fixtures.py
```

## Time the kernel

```bash
cargo bench -p bcpd --bench streaming
```

The bench prints the best of `BCP_BENCH_REPEATS` runs (default 5) for the
`online` and `streaming` workloads of `benchmarks/performance.py`, in both
precisions. It generates its own series, so compare it with the Python
timings by workload and size, not run for run.
