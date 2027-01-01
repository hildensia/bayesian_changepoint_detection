//! Bayesian changepoint detection, the Rust core of the Python package
//! `bayesian-changepoint`: the online recursion of Adams and MacKay (2007)
//! and the offline recursions of Fearnhead (2006).
//!
//! The crate depends on no Python and no array library. A series is a
//! `&[f64]` or an iterator of rows, and results are plain slices and vectors.
//!
//! # Data shapes of the online detector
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
//!   is a table that never moves. For [`MultivariateT`] the record is the
//!   Normal-Wishart posterior: the mean and the Cholesky factor of the
//!   inverse scale matrix. For [`NormalKnownVariance`] it is the posterior
//!   mean, and for [`Poisson`] the shape of the Gamma posterior of the rate.
//! - **Observations.** An `f64` for [`StudentT`], [`NormalKnownVariance`]
//!   and [`Poisson`], and a `[f64]` with one entry per dimension for
//!   [`MultivariateT`].
//! - **Hazard.** `H(r)`, a probability per run length, from a [`Hazard`]:
//!   [`ConstantHazard`], or a table of probabilities, `[f64]` or `Vec<f64>`.
//!   The detector stores `ln H(r)` and `ln(1 - H(r))` per run length.
//! - **Output.** [`OnlineDetector`] exposes the current posterior.
//!   [`online_changepoint_detection`] returns a [`RunLengthPosterior`]: the
//!   matrix `R[r, t]` with one column per prefix of the series, and the MAP
//!   run length of each column. [`viterbi_changepoints`] returns
//!   [`MapRunLengths`]: the most probable sequence of run lengths, one per
//!   prefix of the series, and its log probability.
//!
//! # Data shapes of the offline recursions
//!
//! - **Segment likelihood.** `P[a, t]`, the log marginal likelihood of
//!   `data[a..=t]` as one segment, from a [`SegmentLikelihood`]. It fills
//!   one row at a time, all segments with the same start. For
//!   [`SegmentStudentT`] the state is the data and a table of constants by
//!   segment length, and a row accumulates the mean and the scatter of its
//!   segments from its first observation on. For
//!   [`SegmentMultivariateT`], whose series holds `dims` values per
//!   observation, it is the centered data, the Cholesky factor of the prior
//!   scale matrix, and the same table. For [`SegmentNormalKnownVariance`] it
//!   is the data and two constants by segment length, with the same row. For
//!   [`SegmentPoisson`] it is the prefix sums of the counts and of the
//!   logarithms of their factorials. [`PerDimension`] holds one of these
//!   three models per dimension of a series and sums their rows. For
//!   [`SegmentIndependentFeatures`] and [`SegmentFullCovariance`] the state
//!   is the data and a table of constants by segment length, and a row
//!   accumulates its sums from its first observation on.
//! - **Length prior.** `ln g(l)` per segment length, a [`LengthPrior`].
//! - **Output.** [`offline_changepoint_detection`] returns
//!   [`OfflineTables`]: `Q` with one entry per observation, and the matrices
//!   `P` and `Pcp` in row-major order. [`offline_changepoint_marginals`]
//!   returns one log probability per position between two observations, in
//!   `O(n)` memory.
//! - **Transition matrix.** `W[a, t]`, the probability that the segment
//!   starting at `a` ends at `t`. The rows of `Pcp` are products with it,
//!   and [`ProductSettings`] says how they keep entries below the range of
//!   `f64`.
//!
//! # Precision
//!
//! The state type `T` of the online detector is [`f32`] or [`f64`] (the
//! sealed trait [`Real`]). Observations and prior parameters are `f64` in
//! both cases. The offline recursions are `f64` throughout, in log space.
//!
//! # Example
//!
//! ```
//! use bcpd::{map_changepoints, online_changepoint_detection, ConstantHazard, StudentT};
//!
//! let mut data = vec![0.1, -0.2, 0.0, 0.3, -0.1, 0.2, -0.3, 0.1];
//! data.extend([5.1, 4.8, 5.0, 5.3, 4.9, 5.2, 4.7, 5.1]);
//! let hazard = ConstantHazard::new(100.0)?;
//! let likelihood = StudentT::<f64>::new(0.1, 0.01, 1.0, 0.0)?;
//! let result = online_changepoint_detection(&data, hazard, likelihood, None)?;
//! assert_eq!(map_changepoints(result.map_run_lengths(), 0), vec![8]);
//! # Ok::<(), bcpd::Error>(())
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod batch;
mod detector;
mod error;
mod hazard;
mod length_prior;
mod likelihood;
mod logspace;
mod multivariate_t;
mod normal_known_variance;
mod offline;
mod poisson;
mod real;
mod segment;
mod segment_multivariate_t;
mod segment_normal_known_variance;
mod segment_per_dimension;
mod segment_poisson;
mod segment_xuan_murphy;
mod student_t;
mod transition;
mod viterbi;

pub use batch::{map_changepoints, online_changepoint_detection, RunLengthPosterior};
pub use detector::OnlineDetector;
pub use error::Error;
pub use hazard::{ConstantHazard, Hazard};
pub use length_prior::LengthPrior;
pub use likelihood::{Likelihood, Rejection};
pub use multivariate_t::MultivariateT;
pub use normal_known_variance::NormalKnownVariance;
pub use offline::{
    offline_changepoint_detection, offline_changepoint_detection_into,
    offline_changepoint_marginals, offline_changepoint_marginals_with, OfflineTables,
};
pub use poisson::Poisson;
pub use real::Real;
pub use segment::{SegmentLikelihood, SegmentStudentT};
pub use segment_multivariate_t::SegmentMultivariateT;
pub use segment_normal_known_variance::SegmentNormalKnownVariance;
pub use segment_per_dimension::PerDimension;
pub use segment_poisson::SegmentPoisson;
pub use segment_xuan_murphy::{SegmentFullCovariance, SegmentIndependentFeatures};
pub use student_t::StudentT;
pub use transition::ProductSettings;
pub use viterbi::{viterbi_changepoints, viterbi_changepoints_with, MapRunLengths};
