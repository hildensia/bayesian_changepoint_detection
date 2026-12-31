//! The interface between the run-length recursion and a predictive model.

use crate::error::Error;
use crate::real::Real;

/// Why a model does not accept an observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// A component is NaN or infinite.
    NonFinite,
    /// The observation has `got` components and the model has `expected`.
    Dimension {
        /// The number of components of the model.
        expected: usize,
        /// The number of components of the observation.
        got: usize,
    },
    /// The model takes counts, and the observation is negative or has a
    /// fractional part.
    NotACount,
}

impl Rejection {
    /// The error for the observation at position `index`.
    pub fn at(self, index: usize) -> Error {
        match self {
            Rejection::NonFinite => Error::NonFiniteObservation { index },
            Rejection::Dimension { expected, got } => Error::ObservationDimension {
                index,
                expected,
                got,
            },
            Rejection::NotACount => Error::NotACount { index },
        }
    }
}

/// A conjugate model that scores one observation under every run length.
///
/// The model keeps one set of posterior statistics per run length. Entry
/// `r` describes a segment that holds the last `r` observations, so entry 0
/// is always the prior. After `t` accepted observations the model tracks
/// `min(t, limit - 1) + 1` run lengths, where `limit` is the argument of
/// the latest [`absorb`](Likelihood::absorb).
///
/// The detector calls [`check`](Likelihood::check), then
/// [`log_predictive`](Likelihood::log_predictive) and, if it accepts the
/// observation, [`absorb`](Likelihood::absorb). The last two may assume an
/// observation that `check` accepts.
/// `log_predictive` takes `&self`, so a rejected observation cannot change
/// the model.
pub trait Likelihood<T: Real> {
    /// One observation: `f64` for a univariate model, `[f64]` for a
    /// multivariate one.
    type Observation: ?Sized;

    /// Whether the model can score `x`.
    ///
    /// # Errors
    ///
    /// The [`Rejection`] that says why not.
    fn check(&self, x: &Self::Observation) -> Result<(), Rejection>;

    /// Prepares for `run_lengths` tracked run lengths, so that later calls
    /// to `absorb` do not allocate while the count stays within it.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfMemory`] if the model checks its allocation and it
    /// fails.
    fn reserve(&mut self, run_lengths: usize) -> Result<(), Error>;

    /// The number of run lengths tracked now, the prior included.
    fn run_lengths(&self) -> usize;

    /// Writes `ln p(x | the last r observations)` to `out[r]`, for every
    /// tracked run length `r`. `out.len()` equals
    /// [`run_lengths`](Likelihood::run_lengths).
    fn log_predictive(&self, x: &Self::Observation, out: &mut [T]);

    /// Adds `x` to every run: entry `r + 1` becomes the old entry `r`
    /// updated with `x`, and entry 0 is the prior again. Entries at
    /// `limit` and above are dropped.
    fn absorb(&mut self, x: &Self::Observation, limit: usize);
}
