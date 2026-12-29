# Rust core

`rust/` is a Cargo workspace with one crate, `bcp-core`. The crate computes
Bayesian online changepoint detection (Adams and MacKay 2007) with a
univariate Student-t likelihood, with the semantics of the Python detectors
`online_changepoint_detection` and `OnlineChangepointDetector`.

The crate is experimental. The Python package does not use it yet, and the
crate is not published.

`bcp-core` has no Python, PyO3 or NumPy dependency, so another Rust project
can depend on it directly. A separate crate in this workspace will wrap it
for Python later. The name says both things: `bcp` for Bayesian changepoint,
`core` for the part that has no bindings. Its one dependency is `libm`, for
the log-gamma function that `std` does not have.

## Use the crate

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
  `torch_underflow.txt` pins both behaviors.
- The Student-t normalizing constant of each run length is computed once,
  in `f64`. Torch computes it in float32 at every step. Both stay within
  5e-6 of a float64 recursion on the benchmark series.
- `StudentT::new` rejects a prior with `alpha`, `beta` or `kappa` that is
  not positive and finite. The Python class accepts it and returns NaN.
- An `update` that cannot produce a finite posterior returns
  `Error::DegeneratePosterior` and leaves the detector unchanged. This
  needs overflow in the statistics: with `f32` state, observations about
  `1e19` apart.

## Run the checks

Run these commands from `rust/`.

```bash
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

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
