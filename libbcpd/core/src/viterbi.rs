//! The most probable run-length path of a series.

use crate::error::Error;
use crate::hazard::{Hazard, LogHazard};
use crate::likelihood::Likelihood;
use crate::real::Real;

/// The most probable sequence of run lengths of a series, and its log
/// probability. The result of [`viterbi_changepoints`].
#[derive(Debug, Clone, PartialEq)]
pub struct MapRunLengths {
    run_lengths: Vec<usize>,
    log_probability: f64,
}

impl MapRunLengths {
    /// The run length on the path after `t` observations, for `t = 0..=n`.
    /// Entry 0 is 0. A 0 at `t >= 1` closes the segment that ends with
    /// observation `t - 1`.
    pub fn run_lengths(&self) -> &[usize] {
        &self.run_lengths
    }

    /// The indices `t >= 1` where the path has run length 0, in increasing
    /// order: a new segment starts at observation `t`. The path can end
    /// with run length 0, and `n` is then the last entry, although the
    /// series has no observation `n`. A constant hazard above 1/2 does
    /// that.
    pub fn changepoints(&self) -> Vec<usize> {
        (1..self.run_lengths.len())
            .filter(|&t| self.run_lengths[t] == 0)
            .collect()
    }

    /// The logarithm of the joint probability of the path and the series:
    /// the predictive density of every observation given its run, times
    /// `H(r)` or `1 - H(r)` for the transition after it.
    pub fn log_probability(&self) -> f64 {
        self.log_probability
    }
}

/// The most probable sequence of run lengths under the model of the online
/// detector: the MAP segmentation of the series. The counterpart of the
/// Python function of the same name.
///
/// [`online_changepoint_detection`](crate::online_changepoint_detection)
/// sums over the paths that reach a run length. This function keeps the
/// best one. With `V(r)` the log probability of the best path that ends at
/// run length `r`, predictive density `p(x | r)` and hazard `H(r)`, an
/// observation `x` gives
///
/// ```text
/// V'(r + 1) = V(r) + ln p(x | r) + ln(1 - H(r))
/// V'(0)     = max over r of V(r) + ln p(x | r) + ln H(r)
/// ```
///
/// from `V = [0]`. This is the recursion of Adams and MacKay (2007),
/// algorithm 1, with a maximum in place of the sum, and without the
/// normalization, which changes no maximum. The path ends at the largest
/// `V(r)` after the last observation, and follows back the run length that
/// each maximum came from. On a tie the smallest run length wins, in both
/// places.
///
/// `V` and the statistics of the likelihood are in `T`. The largest
/// `ln p(x | r)` of each observation is subtracted from all of them, which
/// changes no maximum either, and the sum of those terms is kept apart in
/// `f64`. The largest is taken over the run lengths that a path reaches.
/// Without the subtraction, an observation whose every density is
/// near `-1e19` would put that term in every `V(r)`, where the logarithm
/// of the hazard is below the spacing of `f64`.
///
/// Only the run length 0 has more than one predecessor, so the function
/// stores one predecessor per observation. Memory is `O(n)` and time
/// `O(n^2)`.
///
/// `data` and `likelihood` are those of
/// [`online_changepoint_detection`](crate::online_changepoint_detection).
/// The hazard is read at the run lengths `0..n`.
///
/// # Errors
///
/// [`Error::EmptyData`] for an empty series, [`Error::UsedLikelihood`] if
/// `likelihood` has absorbed observations, and the error of the first
/// observation that the likelihood rejects. [`Error::HazardUndefined`] and
/// [`Error::HazardOutOfRange`] if the hazard has no value or no probability
/// at a run length below `n`. [`Error::DegeneratePosterior`] if, after an
/// observation, no path has a positive probability, or if a predictive
/// density is NaN or `+inf`. [`Error::OutOfMemory`] if the likelihood
/// cannot allocate its statistics.
pub fn viterbi_changepoints<'a, T, H, L>(
    data: impl IntoIterator<Item = &'a L::Observation, IntoIter: ExactSizeIterator + Clone>,
    hazard: H,
    likelihood: L,
) -> Result<MapRunLengths, Error>
where
    T: Real,
    H: Hazard,
    L: Likelihood<T>,
    L::Observation: 'a,
{
    viterbi_changepoints_with(data, hazard, likelihood, &mut || false)
}

/// [`viterbi_changepoints`] with a callback, called once per observation.
/// The computation stops with [`Error::Interrupted`] when `interrupt`
/// returns `true`.
pub fn viterbi_changepoints_with<'a, T, H, L>(
    data: impl IntoIterator<Item = &'a L::Observation, IntoIter: ExactSizeIterator + Clone>,
    hazard: H,
    mut likelihood: L,
    interrupt: &mut dyn FnMut() -> bool,
) -> Result<MapRunLengths, Error>
where
    T: Real,
    H: Hazard,
    L: Likelihood<T>,
    L::Observation: 'a,
{
    let data = data.into_iter();
    let observations = data.len();
    if observations == 0 {
        return Err(Error::EmptyData);
    }
    if likelihood.run_lengths() != 1 {
        return Err(Error::UsedLikelihood);
    }
    // Before any allocation that grows with the series.
    for (index, x) in data.clone().enumerate() {
        likelihood.check(x).map_err(|why| why.at(index))?;
    }
    let mut log_hazard = LogHazard::new();
    log_hazard.extend(&hazard, observations)?;
    likelihood.reserve(observations)?;

    // `scores[r]` is V(r) minus `subtracted`. After `t` observations it has
    // `t + 1` entries.
    let mut scores = Vec::with_capacity(observations + 1);
    scores.push(T::ZERO);
    let mut subtracted = 0.0_f64;
    let mut densities = vec![T::ZERO; observations];
    // The run length before observation `t` on the best path that ends
    // with a changepoint after it.
    let mut origins = Vec::with_capacity(observations);
    for (t, x) in data.enumerate() {
        if interrupt() {
            return Err(Error::Interrupted);
        }
        let densities = &mut densities[..=t];
        likelihood.log_predictive(x, densities);
        let mut largest = T::NEG_INFINITY;
        for (&density, &score) in densities.iter().zip(&scores) {
            if !(density.is_finite() || density == T::NEG_INFINITY) {
                return Err(Error::DegeneratePosterior { index: t });
            }
            // A run length that no path reaches takes no part: its density
            // can be far above the others.
            if score > T::NEG_INFINITY && density > largest {
                largest = density;
            }
        }
        if largest == T::NEG_INFINITY {
            return Err(Error::DegeneratePosterior { index: t });
        }
        subtracted += largest.to_f64();
        scores.push(T::NEG_INFINITY);
        let mut changepoint = T::NEG_INFINITY;
        let mut origin = 0;
        let mut growth = T::NEG_INFINITY;
        // Downward, so that each V(r) is read before V'(r) replaces it,
        // and `>=` leaves the smallest run length of a tie in `origin`.
        for r in (0..=t).rev() {
            if scores[r] == T::NEG_INFINITY {
                scores[r + 1] = T::NEG_INFINITY;
                continue;
            }
            let joint = scores[r] + (densities[r] - largest);
            let grown = joint + log_hazard.survival[r];
            scores[r + 1] = grown;
            if grown > growth {
                growth = grown;
            }
            let ended = joint + log_hazard.end[r];
            if ended >= changepoint {
                changepoint = ended;
                origin = r;
            }
        }
        scores[0] = changepoint;
        origins.push(origin);
        if changepoint == T::NEG_INFINITY && growth == T::NEG_INFINITY {
            return Err(Error::DegeneratePosterior { index: t });
        }
        // No later observation reads a run length of `observations`.
        likelihood.absorb(x, observations);
    }

    let mut last = 0;
    for (r, &score) in scores.iter().enumerate() {
        if score > scores[last] {
            last = r;
        }
    }
    let mut run_lengths = vec![0; observations + 1];
    run_lengths[observations] = last;
    for t in (0..observations).rev() {
        run_lengths[t] = match run_lengths[t + 1] {
            0 => origins[t],
            run_length => run_length - 1,
        };
    }
    Ok(MapRunLengths {
        run_lengths,
        log_probability: scores[last].to_f64() + subtracted,
    })
}
