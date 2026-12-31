//! The whole series at once: the run-length matrix `R`.

use crate::detector::OnlineDetector;
use crate::error::Error;
use crate::hazard::Hazard;
use crate::likelihood::Likelihood;
use crate::real::Real;

/// The run-length posterior after every prefix of a series: the matrix `R`
/// of the Python `online_changepoint_detection`.
///
/// `R[r, t]` is `P(run length = r | the first t observations)`. Column `t`
/// is the posterior after `t` observations, for `t = 0..=n`. Column 0 is
/// the prior, all mass at run length 0. Under a constant hazard and no bound, `R[0, t]`
/// equals the hazard for every `t >= 1` and says nothing about the data. A
/// change at index `tau` shows as mass at run length `k` in column
/// `tau + k`.
///
/// `R` is zero where `r > t`, so only the nonzero part of each column is
/// stored, one column after the other: `(n + 1)(n + 2) / 2` values instead
/// of `(n + 1)^2`. With a bound `k` on the run length a column holds at
/// most `k + 1` values.
#[derive(Debug, Clone, PartialEq)]
pub struct RunLengthPosterior<T> {
    observations: usize,
    /// The largest number of run lengths in a column.
    limit: usize,
    columns: Vec<T>,
    map_run_lengths: Vec<usize>,
}

impl<T: Real> RunLengthPosterior<T> {
    /// The number of observations `n`. There are `n + 1` columns.
    pub fn observations(&self) -> usize {
        self.observations
    }

    /// Column `t`: `R[r, t]` for `r = 0..=min(t, max_run_length)`.
    ///
    /// # Panics
    ///
    /// If `t > observations()`.
    pub fn column(&self, t: usize) -> &[T] {
        assert!(t <= self.observations, "column {t} is out of range");
        &self.columns[self.offset(t)..self.offset(t + 1)]
    }

    /// `R[run_length, t]`, which is 0 for a run length the column does not
    /// hold.
    ///
    /// # Panics
    ///
    /// If `t > observations()`.
    pub fn probability(&self, run_length: usize, t: usize) -> T {
        self.column(t).get(run_length).copied().unwrap_or(T::ZERO)
    }

    /// The most probable run length after `t` observations, for
    /// `t = 0..=n`: the argmax of each column, the smallest on a tie.
    pub fn map_run_lengths(&self) -> &[usize] {
        &self.map_run_lengths
    }

    /// `R` as a dense `(n + 1) x (n + 1)` matrix in row-major order: entry
    /// `r * (n + 1) + t` is `R[r, t]`.
    pub fn to_dense(&self) -> Vec<T> {
        let side = self.observations + 1;
        let mut dense = vec![T::ZERO; side * side];
        for t in 0..side {
            for (r, &value) in self.column(t).iter().enumerate() {
                dense[r * side + t] = value;
            }
        }
        dense
    }

    /// The probability that a segment started at each index, judged `lag`
    /// observations later: entry `tau` is `R[lag, tau + lag]`, for
    /// `tau = 0..=n - lag`. The Python `changepoint_probabilities`.
    ///
    /// # Errors
    ///
    /// [`Error::LagOutOfRange`] if `lag > n`, or if `lag` is above the
    /// bound on the run length: no column holds that run length.
    pub fn changepoint_probabilities(&self, lag: usize) -> Result<Vec<T>, Error> {
        let max = self.observations.min(self.limit - 1);
        if lag > max {
            return Err(Error::LagOutOfRange { lag, max });
        }
        Ok((lag..=self.observations)
            .map(|t| self.probability(lag, t))
            .collect())
    }

    /// Where column `t` starts in `columns`: column `j` holds
    /// `min(j + 1, limit)` values.
    fn offset(&self, t: usize) -> usize {
        packed_len(t, self.limit)
    }
}

/// The number of values in the first `columns` columns.
fn packed_len(columns: usize, limit: usize) -> usize {
    let full = columns.min(limit);
    full * (full + 1) / 2 + (columns - full) * limit
}

/// Runs the detector over `data` and returns the run-length matrix with the
/// MAP run length of each column. The counterpart of the Python function of
/// the same name, plus the `max_run_length` of `OnlineChangepointDetector`.
///
/// `data` yields one observation at a time: a `&[f64]` series for a
/// univariate model, and `rows.chunks_exact(dims)` for a multivariate one
/// whose observations are the rows of a matrix in row-major order.
///
/// `likelihood` must be fresh. `max_run_length = None` gives the exact
/// posterior, and so does a bound of the number of observations or more,
/// which is treated as no bound.
///
/// # Errors
///
/// [`Error::EmptyData`] for an empty series, and every error of
/// [`OnlineDetector::new`] and [`OnlineDetector::update`], whose `index` is
/// then the position in `data`.
pub fn online_changepoint_detection<'a, T, H, L>(
    data: impl IntoIterator<Item = &'a L::Observation, IntoIter: ExactSizeIterator + Clone>,
    hazard: H,
    likelihood: L,
    max_run_length: Option<usize>,
) -> Result<RunLengthPosterior<T>, Error>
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
    // Before any allocation that grows with the series.
    for (index, x) in data.clone().enumerate() {
        likelihood.check(x).map_err(|why| why.at(index))?;
    }
    // No run exceeds the series, so a bound that long drops nothing. Without
    // it the buffers follow the series and not the bound. `usize::MAX` stays,
    // for the detector to reject.
    let max_run_length = max_run_length.filter(|&k| k < observations || k == usize::MAX);
    let mut detector = OnlineDetector::new(hazard, likelihood, max_run_length)?;
    let limit = max_run_length.map_or(observations + 1, |k| k + 1);
    detector.reserve(observations)?;

    let mut columns = Vec::with_capacity(packed_len(observations + 1, limit));
    let mut map_run_lengths = Vec::with_capacity(observations + 1);
    columns.extend_from_slice(detector.run_length_posterior());
    map_run_lengths.push(detector.map_run_length());
    for x in data {
        columns.extend_from_slice(detector.update(x)?);
        map_run_lengths.push(detector.map_run_length());
    }
    Ok(RunLengthPosterior {
        observations,
        limit,
        columns,
        map_run_lengths,
    })
}

/// Segment starts implied by the MAP run lengths. The Python
/// `get_map_changepoints`.
///
/// `map_run_lengths[t]` is the MAP run length after `t` observations, so
/// the current segment started at index `t - map_run_lengths[t]`. Each
/// time that start moves forward, the new start is a changepoint. The
/// result is sorted, without repeats and without index 0. A start closer
/// than `min_separation` to the last one kept is dropped.
pub fn map_changepoints(map_run_lengths: &[usize], min_separation: usize) -> Vec<usize> {
    let start = |t: usize| t as i64 - map_run_lengths[t] as i64;
    let mut starts: Vec<usize> = (1..map_run_lengths.len())
        .filter(|&t| start(t) > start(t - 1) && start(t) > 0)
        .map(|t| start(t) as usize)
        .collect();
    starts.sort_unstable();
    starts.dedup();
    let mut kept: Vec<usize> = Vec::with_capacity(starts.len());
    for candidate in starts {
        match kept.last() {
            Some(&last) if candidate - last < min_separation => {}
            _ => kept.push(candidate),
        }
    }
    kept
}
