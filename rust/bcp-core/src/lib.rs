//! Bayesian online changepoint detection (Adams and MacKay 2007), the Rust
//! core of the Python package `bayesian-changepoint`.
//!
//! The crate depends on no Python and no array library. A series is a
//! `&[f64]`, and results are plain slices and vectors.
//!
//! # Data shapes
//!
//! - **Run-length posterior.** A vector indexed by run length `r`, the
//!   number of observations since the last changepoint. The state is its
//!   logarithm, and the probabilities are kept beside it for callers. After
//!   `t` observations it has `t + 1` entries, or at most
//!   `max_run_length + 1`.
//! - **Sufficient statistics.** One record per run length, owned by the
//!   [`Likelihood`]. For [`StudentT`] the record is the Normal-Gamma
//!   posterior of the last `r` observations. The part that depends on the
//!   data (mean, `beta`) moves up one run length per observation. The part
//!   that depends on `r` only (`kappa`, `alpha`, the normalizing constant)
//!   is a table that never moves.
//! - **Hazard.** `H(r)`, a probability per run length, from a [`Hazard`].
//!   The detector stores `ln H(r)` and `ln(1 - H(r))` per run length.
//! - **Output.** [`OnlineDetector`] exposes the current posterior.
//!   [`online_changepoint_detection`] returns a [`RunLengthPosterior`]: the
//!   matrix `R[r, t]` with one column per prefix of the series, and the MAP
//!   run length of each column.
//!
//! # Precision
//!
//! The state type `T` is [`f32`] or [`f64`] (the sealed trait [`Real`]).
//! Observations and prior parameters are `f64` in both cases, as in the
//! Torch backend, whose state is float32.
//!
//! # Example
//!
//! ```
//! use bcp_core::{map_changepoints, online_changepoint_detection, ConstantHazard, StudentT};
//!
//! let mut data = vec![0.1, -0.2, 0.0, 0.3, -0.1, 0.2, -0.3, 0.1];
//! data.extend([5.1, 4.8, 5.0, 5.3, 4.9, 5.2, 4.7, 5.1]);
//! let hazard = ConstantHazard::new(100.0)?;
//! let likelihood = StudentT::<f64>::new(0.1, 0.01, 1.0, 0.0)?;
//! let result = online_changepoint_detection(&data, hazard, likelihood, None)?;
//! assert_eq!(map_changepoints(result.map_run_lengths(), 0), vec![8]);
//! # Ok::<(), bcp_core::Error>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod batch;
mod detector;
mod error;
mod hazard;
mod likelihood;
mod real;
mod student_t;

pub use batch::{map_changepoints, online_changepoint_detection, RunLengthPosterior};
pub use detector::OnlineDetector;
pub use error::Error;
pub use hazard::{ConstantHazard, Hazard};
pub use likelihood::Likelihood;
pub use real::Real;
pub use student_t::StudentT;
