//! Marginal likelihoods of whole segments, for the offline recursions.

use crate::error::Error;

/// `ln(2 pi)`.
pub(crate) const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// A model that gives the marginal likelihood of any segment of one series,
/// with the parameters of the segment integrated out.
///
/// The offline recursions ask for all segments with one start at a time, so
/// an implementation prepares what it needs from the series once, such as
/// prefix sums or a copy, and fills a row per call.
pub trait SegmentLikelihood {
    /// The number of observations `n` of the series.
    fn observations(&self) -> usize;

    /// Writes `ln p(data[start..=start + j])` to `out[j]`, the log marginal
    /// likelihood of the segment of `j + 1` observations that starts at
    /// `start`. `out.len()` equals `observations() - start`.
    ///
    /// A value is finite or `-inf`, for a segment the model gives
    /// probability 0. It is never NaN or `+inf`.
    fn log_marginals(&self, start: usize, out: &mut [f64]);
}

/// Checks a univariate series for the models that take the moments of a
/// segment from [`RowMoments`].
///
/// # Errors
///
/// [`Error::EmptyData`], [`Error::NonFiniteObservation`], and
/// [`Error::ScatterOverflow`] if the sum of the squared distances to the
/// mean of the series is not finite. That sum bounds the scatter of every
/// segment.
pub(crate) fn check_series(data: &[f64]) -> Result<(), Error> {
    if data.is_empty() {
        return Err(Error::EmptyData);
    }
    if let Some(index) = data.iter().position(|x| !x.is_finite()) {
        return Err(Error::NonFiniteObservation { index });
    }
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let scatter: f64 = data.iter().map(|x| (x - mean) * (x - mean)).sum();
    if !scatter.is_finite() {
        return Err(Error::ScatterOverflow);
    }
    Ok(())
}

/// The mean and the scatter of the segments of a univariate series with one
/// start, in the order of their lengths.
///
/// Observations are relative to the first one of the row. So a segment
/// keeps its precision when the series is far from 0, and when the segment
/// is far from the mean of the series, for example a regime near `1e8` next
/// to one near 0. The scatter grows by one non-negative term per
/// observation (Welford's update) and is never a difference of sums. The
/// Python classes take the same moments along a row
/// (`_CumsumLikelihood._row_moments`).
pub(crate) struct RowMoments {
    first: f64,
    /// The number of observations so far.
    pub(crate) length: f64,
    /// The sum of the observations minus `first`.
    sum: f64,
    /// The mean of the observations minus `first`.
    pub(crate) mean: f64,
    /// The sum of the squared distances of the observations to their mean.
    pub(crate) scatter: f64,
}

impl RowMoments {
    pub(crate) fn new(first: f64) -> Self {
        Self {
            first,
            length: 0.0,
            sum: 0.0,
            mean: 0.0,
            scatter: 0.0,
        }
    }

    /// Adds the next observation of the row. The first one is `first`.
    /// `inverse` is 1 over the new length: the caller may hold a table of
    /// it, and a division here bounds the speed of the loop.
    pub(crate) fn push(&mut self, x: f64, inverse: f64) {
        let before = self.length;
        self.length += 1.0;
        let y = x - self.first;
        let from_mean = y - self.mean;
        self.sum += y;
        self.mean = self.sum * inverse;
        // Weighted before it is squared: the square alone can overflow
        // where the scatter does not.
        self.scatter += (before * inverse * from_mean) * from_mean;
    }
}

/// Normal data with unknown mean and precision under a Normal-Gamma prior:
/// the counterpart of `offline_likelihoods.StudentT` in the Python package,
/// for a univariate series.
///
/// The prior is `precision ~ Gamma(alpha, rate = beta)` and
/// `mean | precision ~ Normal(mu, 1 / (kappa * precision))`. A segment of
/// `m` observations with mean `xbar` and sum of squared deviations `ss` has
/// the marginal likelihood of Murphy (2007), "Conjugate Bayesian analysis of
/// the Gaussian distribution", equations 95 to 97:
///
/// ```text
/// kappa_m = kappa + m          alpha_m = alpha + m / 2
/// beta_m  = beta + ss / 2 + kappa m (xbar - mu)^2 / (2 kappa_m)
///
/// ln p = lgamma(alpha_m) - lgamma(alpha) + alpha ln(beta) - alpha_m ln(beta_m)
///        + (ln(kappa) - ln(kappa_m)) / 2 - (m / 2) ln(2 pi)
/// ```
///
/// Every term but `alpha_m ln(beta_m)` depends on `m` only, so the model
/// keeps their sum in a table by length. `xbar` and `ss` come from
/// `RowMoments`, relative to the first observation of the segment, and the
/// distance to `mu` is `(xbar - first) + (first - mu)`.
#[derive(Debug, Clone)]
pub struct SegmentStudentT {
    alpha: f64,
    beta: f64,
    kappa: f64,
    mu: f64,
    data: Vec<f64>,
    /// `by_length[m]` is the part of `ln p` that depends on `m` only, and
    /// `1 / m`.
    by_length: Vec<(f64, f64)>,
}

impl SegmentStudentT {
    /// The model of `data` with prior parameters `alpha`, `beta`, `kappa`
    /// and `mu`, in the order of the online [`StudentT`](crate::StudentT).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidPrior`] unless `alpha`, `beta` and `kappa` are
    ///   positive and finite and `mu` is finite. The Python class does not
    ///   check them.
    /// - [`Error::EmptyData`] and [`Error::NonFiniteObservation`].
    /// - [`Error::ScatterOverflow`] if the sum of the squared distances to
    ///   the mean is not finite. The Python class returns NaN then.
    pub fn new(data: &[f64], alpha: f64, beta: f64, kappa: f64, mu: f64) -> Result<Self, Error> {
        for (name, value) in [("alpha", alpha), ("beta", beta), ("kappa", kappa)] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::InvalidPrior { name, value });
            }
        }
        if !mu.is_finite() {
            return Err(Error::InvalidPrior {
                name: "mu",
                value: mu,
            });
        }
        check_series(data)?;
        let n = data.len();
        let fixed = alpha * beta.ln() - libm::lgamma(alpha) + 0.5 * kappa.ln();
        let by_length = (0..=n)
            .map(|m| {
                let m = m as f64;
                let constant = libm::lgamma(alpha + 0.5 * m) + fixed
                    - 0.5 * (kappa + m).ln()
                    - 0.5 * m * LN_2PI;
                (constant, 1.0 / m)
            })
            .collect();
        Ok(Self {
            alpha,
            beta,
            kappa,
            mu,
            data: data.to_vec(),
            by_length,
        })
    }
}

impl SegmentLikelihood for SegmentStudentT {
    fn observations(&self) -> usize {
        self.data.len()
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.observations() - start);
        let row = &self.data[start..];
        let Some(&first) = row.first() else {
            return;
        };
        let first_minus_mu = first - self.mu;
        let mut moments = RowMoments::new(first);
        let constants = &self.by_length[1..];
        for ((slot, x), (constant, inverse)) in out.iter_mut().zip(row).zip(constants) {
            moments.push(*x, *inverse);
            let m = moments.length;
            let deviation = moments.mean + first_minus_mu;
            let beta = self.beta
                + 0.5 * moments.scatter
                + self.kappa * m * (deviation * deviation) / (2.0 * (self.kappa + m));
            *slot = constant - (self.alpha + 0.5 * m) * beta.ln();
        }
    }
}
