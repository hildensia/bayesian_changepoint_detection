# Rust core

`rust/` is a Cargo workspace with two crates. Both are experimental, and
neither is published.

- `bcp-core` computes Bayesian online changepoint detection (Adams and MacKay
  2007) with a univariate Student-t likelihood. It has the semantics of the
  Python detectors `online_changepoint_detection` and
  `OnlineChangepointDetector`.
- `bcp-py` wraps `bcp-core` for Python, with PyO3 and rust-numpy. Maturin
  builds it into the extension module `bayesian_changepoint_rust`, which the
  Python package loads when a caller passes `backend="rust"`.

`bcp-core` has no Python, PyO3 or NumPy dependency, so another Rust project
can depend on it directly. Its one dependency is `libm`, for the log-gamma
function that `std` does not have.

## Build the Python extension

Install a [Rust toolchain](https://rustup.rs), 1.85 or later. Then run this
command from the repository root, in the Python environment that has
`bayesian-changepoint`:

```bash
pip install ./rust/bcp-py
```

`pip` downloads Maturin and builds with optimization. If you call Maturin
yourself, pass `--release`, because `maturin develop` builds without
optimization by default. `bayesian_changepoint_rust.BUILD_PROFILE` says which
build you have.

Run the Python suite after a change to either crate. The tests of the Rust
backend skip themselves when the extension is not installed:

```bash
pip install ./rust/bcp-py && pytest
```

The section "Rust backend" of [`docs/usage.md`](../docs/usage.md) describes
the Python side: how to select the backend, which models it supports, and how
its results differ from those of Torch.

## The extension module

The module has one function and one class. The Python package is their only
intended caller, and it must come from the same checkout.

- `online_changepoint_detection(data, out, lam, alpha, beta, kappa, mu)`
  writes the run-length matrix to `out` and returns the MAP run lengths. The
  caller allocates `out`, so a series too long for memory raises the same
  error as in Torch.
- `OnlineDetector(lam, alpha, beta, kappa, mu, max_run_length=None)` has
  `update(x)`, `update_many(data)`, `run_length_posterior()`, `t` and
  `map_run_length`.

The state is `f32`, as in Torch. The module reads a contiguous float64 array
in place and copies any other layout once. Native loops release the GIL. They
take it back every 256 observations, so Ctrl-C works during a long call. Do not
write to the input array from another thread during a call.

### Names

The names are provisional until a release decides them.

- `bcp` stands for Bayesian changepoint. `core` is the part without bindings,
  and `py` is the part that binds it to Python.
- The distribution `bayesian-changepoint-rust` and the module
  `bayesian_changepoint_rust` have the same name, so `pip list` and a
  traceback point at each other. The prefix is the name of the main
  distribution, and the suffix is the value of `backend`. A short name such as
  `bcp` could be confused with the R package `bcp`, which implements another
  algorithm.

The classifier `Private :: Do Not Upload` in `bcp-py/pyproject.toml` makes
PyPI reject an upload by mistake.

## Use the Rust crate

```rust
use bcp_core::{map_changepoints, online_changepoint_detection, ConstantHazard, OnlineDetector, StudentT};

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

`Hazard` and `Likelihood` are traits. `ConstantHazard` and `StudentT` are
the first implementations. The state type is `f32` or `f64`. Observations
and prior parameters are `f64` in both cases. `cargo doc --open` has the
full reference, and the crate documentation names the data shapes.

## What matches the Python detectors

- Column `t` of `R` is the posterior after `t` observations. Under a
  constant hazard, run length 0 has the probability of the hazard.
- `max_run_length` drops the longer run lengths after each update and
  renormalizes the rest, as `OnlineChangepointDetector` does.
- `ConstantHazard::new` rejects `lam` below 1 and NaN.
- Means are kept relative to the first observation, so data near `1e10`
  keep their changepoints.

## What differs from the Python detectors

- The recursion runs on logarithms. When every predictive density of an
  observation is below the float32 range, the Torch posterior becomes all
  zeros from that column on, and `get_map_changepoints` then reports every
  later index. The crate returns the float64 posterior.
  `torch_underflow.txt` pins both behaviors. When only some densities are
  below the range, the Torch posterior sums to 1 but can be wrong
  (`test_one_outlier_keeps_the_posterior` in `tests/test_rust_backend.py`).
- The Student-t normalizing constant of each run length is computed once,
  in `f64`. Torch computes it in float32 at every step. On the benchmark
  series of 1,000 points, the `f32` state stays within 3.8e-6 of a float64
  recursion and Torch within 9.3e-6. On 5,000 points, the numbers are 2.3e-5
  and 7.9e-5.
- `StudentT::new` rejects a prior with `alpha`, `beta` or `kappa` that is
  not positive and finite. The Python class accepts it and returns NaN.
- An `update` that cannot produce a finite posterior returns
  `Error::DegeneratePosterior` and leaves the detector unchanged. One cause is
  an observation whose squared distance to the mean, divided by `beta`,
  overflows the state type for every run length. With `f32` state and
  `beta = 0.1` that distance is about `1e19`, and a smaller `beta` lowers it. The
  other cause is `lam = inf` with a `max_run_length` that the stream passes.
  Torch returns zeros in both cases.

## Run the checks

Run these commands from `rust/`.

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

`bcp-py` needs a Python 3.9 or later on the path to compile. Its tests are in
Python, in `tests/test_rust_backend.py`.

`cargo test -- --nocapture` prints every measured difference next to its
tolerance. The largest differences measured when the tolerances were set:

| Reference | Kind | `f64` state | `f32` state |
| --- | --- | --- | --- |
| `scipy.stats.t` log predictive densities | independent math | 3.6e-15 | 5.2e-7 |
| Enumeration of all segmentations | independent math | 2.2e-15 | 7.4e-8 |
| `tests/_reference_bocpd.py`, bounded and unbounded | float64 NumPy | 8.2e-15 | 1.1e-6 |
| Torch detectors, bounded and unbounded | pins Torch (float32) | 3.9e-6 | 6.6e-6 |
| Float64 recursion on the Torch series | float64 NumPy | 2.9e-14 | 4.9e-6 |

The table leaves out `torch_underflow`, where Torch fails. On that series
the crate is within 4.9e-14 (`f64`) and 2.9e-5 (`f32`, with the bound) of
the float64 recursion. On every other series the MAP run length of every
column and the MAP changepoints equal those of Torch.

## Regenerate the fixtures

`cargo test` reads reference results from `bcp-core/tests/fixtures/`. A
Python script writes them from scipy, from the NumPy references of the
Python suite and from the Torch detectors. Run it from the repository root
after a change to a reference:

```bash
PYTHONPATH=. python rust/tools/make_fixtures.py
```

## Time the kernel

```bash
cargo bench -p bcp-core --bench streaming
```

The bench prints the best of `BCP_BENCH_REPEATS` runs (default 5) for the
`online` and `streaming` workloads of `benchmarks/performance.py`, in both
precisions. It generates its own series, so compare it with the Python
timings by workload and size, not run for run.
