//! The interface between the run-length recursion and a predictive model.

use crate::real::Real;

/// A conjugate model that scores one observation under every run length.
///
/// The model keeps one set of posterior statistics per run length. Entry
/// `r` describes a segment that holds the last `r` observations, so entry 0
/// is always the prior. After `t` accepted observations the model tracks
/// `min(t, limit - 1) + 1` run lengths, where `limit` is the argument of
/// the latest [`absorb`](Likelihood::absorb).
///
/// The detector calls [`log_predictive`](Likelihood::log_predictive) and
/// then, if it accepts the observation, [`absorb`](Likelihood::absorb).
/// `log_predictive` takes `&self`, so a rejected observation cannot change
/// the model.
pub trait Likelihood<T: Real> {
    /// One observation: `f64` for a univariate model.
    type Observation: ?Sized;

    /// `true` if every component of the observation is finite.
    fn is_finite(&self, x: &Self::Observation) -> bool;

    /// Prepares for `run_lengths` tracked run lengths, so that later calls
    /// to `absorb` do not allocate while the count stays within it.
    fn reserve(&mut self, run_lengths: usize);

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
