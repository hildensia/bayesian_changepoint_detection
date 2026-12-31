//! Marginal likelihoods of whole segments, for the offline recursions.

use crate::error::Error;

/// `ln(2 pi)`.
pub(crate) const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// A model that gives the marginal likelihood of any segment of one series,
/// with the parameters of the segment integrated out.
///
/// The offline recursions ask for all segments with one start at a time, so
/// an implementation prepares what it needs from the series once, such as
/// prefix sums or a centered copy, and fills a row per call.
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

/// The mean of `data`, and the prefix sums of `y` and of `y^2`, where `y` is
/// the data minus that mean: entry `k` covers the first `k` observations.
///
/// The scatter of a segment is a difference of two entries. On centered
/// data it is not lost to cancellation when the whole series is far from 0.
/// It is in a segment far from the mean of the series, for example a regime
/// near `1e8` next to one near 0. The Python classes take the scatter
/// relative to the first observation of the segment
/// (`_CumsumLikelihood._row_moments`) and keep it there.
///
/// # Errors
///
/// [`Error::EmptyData`], [`Error::NonFiniteObservation`], and
/// [`Error::ScatterOverflow`] if the sum of the squares is not finite.
pub(crate) fn centered_prefix_sums(data: &[f64]) -> Result<(f64, Vec<[f64; 2]>), Error> {
    if data.is_empty() {
        return Err(Error::EmptyData);
    }
    if let Some(index) = data.iter().position(|x| !x.is_finite()) {
        return Err(Error::NonFiniteObservation { index });
    }
    let shift = data.iter().sum::<f64>() / data.len() as f64;
    let mut prefix = Vec::with_capacity(data.len() + 1);
    let mut sums = [0.0, 0.0];
    prefix.push(sums);
    for x in data {
        let y = x - shift;
        sums = [sums[0] + y, sums[1] + y * y];
        prefix.push(sums);
    }
    if !sums[1].is_finite() {
        return Err(Error::ScatterOverflow);
    }
    Ok((shift, prefix))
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
/// keeps their sum in a table by length. `xbar` and `ss` come from prefix
/// sums of the data minus their mean: the within-segment scatter is then
/// not lost to cancellation when the whole series is far from 0.
#[derive(Debug, Clone)]
pub struct SegmentStudentT {
    alpha: f64,
    beta: f64,
    kappa: f64,
    /// The mean of the data minus the prior mean `mu`.
    shift_minus_mu: f64,
    /// `prefix[k]` holds the sums of `y` and of `y^2` over the first `k`
    /// observations, where `y` is the data minus their mean.
    prefix: Vec<[f64; 2]>,
    /// `by_length[m]` is the part of `ln p` that depends on `m` only.
    by_length: Vec<f64>,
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
        let (shift, prefix) = centered_prefix_sums(data)?;
        let n = data.len();
        let fixed = alpha * beta.ln() - libm::lgamma(alpha) + 0.5 * kappa.ln();
        let by_length = (0..=n)
            .map(|m| {
                let m = m as f64;
                libm::lgamma(alpha + 0.5 * m) + fixed - 0.5 * (kappa + m).ln() - 0.5 * m * LN_2PI
            })
            .collect();
        Ok(Self {
            alpha,
            beta,
            kappa,
            shift_minus_mu: shift - mu,
            prefix,
            by_length,
        })
    }
}

impl SegmentLikelihood for SegmentStudentT {
    fn observations(&self) -> usize {
        self.prefix.len() - 1
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.observations() - start);
        let [before, before_squares] = self.prefix[start];
        let ends = &self.prefix[start + 1..];
        let constants = &self.by_length[1..];
        for (j, ((slot, end), constant)) in out.iter_mut().zip(ends).zip(constants).enumerate() {
            let m = (j + 1) as f64;
            let sum = end[0] - before;
            let mean = sum / m;
            // Rounding can leave a negative difference of a few units in
            // the last place.
            let scatter = (end[1] - before_squares - sum * sum / m).max(0.0);
            let deviation = mean + self.shift_minus_mu;
            let beta = self.beta
                + 0.5 * scatter
                + self.kappa * m * (deviation * deviation) / (2.0 * (self.kappa + m));
            *slot = constant - (self.alpha + 0.5 * m) * beta.ln();
        }
    }
}
