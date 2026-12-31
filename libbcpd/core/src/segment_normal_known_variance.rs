//! Normal-Normal marginal likelihood of a segment, with a known variance.

use crate::error::Error;
use crate::segment::{centered_prefix_sums, SegmentLikelihood, LN_2PI};

/// Constants of one segment length `m`.
#[derive(Debug, Clone, Copy)]
struct LengthConstants {
    /// `c_m = variance + m prior_variance`.
    c: f64,
    /// `-(m ln(2 pi) + (m - 1) ln(variance) + ln(c_m)) / 2`.
    log_norm: f64,
}

/// Normal data with a known variance and a Normal prior on the mean: the
/// counterpart of `offline_likelihoods.NormalKnownVariance` in the Python
/// package, for a univariate series.
///
/// The data of a segment are `Normal(mean, variance)` and the prior is
/// `mean ~ Normal(mu, prior_variance)`. The marginal likelihood of a segment
/// is equation 42 of Murphy (2007), "Conjugate Bayesian analysis of the
/// Gaussian distribution", section 2.5. With the segment mean `xbar`, the
/// sum of squared deviations `ss` from it and `c_m = variance + m
/// prior_variance`, the exponent of that equation is the sum of two
/// squares, the form of the Python class:
///
/// ```text
/// ln p = -(m / 2) ln(2 pi) - ((m - 1) / 2) ln(variance) - ln(c_m) / 2
///        - ss / (2 variance) - m (xbar - mu)^2 / (2 c_m)
/// ```
///
/// `xbar` and `ss` come from prefix sums of the data minus their mean, and
/// the distance to `mu` is `(xbar - shift) + (shift - mu)`. So a series near
/// `1e10` keeps the precision of one near 0. The Python class takes both
/// relative to the first observation of the segment, which also keeps a
/// segment far from the mean of the series.
///
/// The terms that depend on `m` only are in a table by length, computed
/// once. The Python class computes them for every segment.
#[derive(Debug, Clone)]
pub struct SegmentNormalKnownVariance {
    variance: f64,
    /// The mean of the data minus the prior mean `mu`.
    shift_minus_mu: f64,
    /// `prefix[k]` holds the sums of `y` and of `y^2` over the first `k`
    /// observations, where `y` is the data minus their mean.
    prefix: Vec<[f64; 2]>,
    /// Indexed by segment length.
    by_length: Vec<LengthConstants>,
}

impl SegmentNormalKnownVariance {
    /// The model of `data` with observation variance `variance`, prior mean
    /// `mu` and prior variance `prior_variance` of the mean, in the order of
    /// the online [`NormalKnownVariance`](crate::NormalKnownVariance).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidPrior`] unless `variance` and `prior_variance` are
    ///   positive and finite and `mu` is finite, and for a `prior_variance`
    ///   whose product with the number of observations is not finite. The
    ///   Python class rejects a variance that is not positive, and accepts
    ///   the rest.
    /// - [`Error::EmptyData`] and [`Error::NonFiniteObservation`].
    /// - [`Error::ScatterOverflow`] if the sum of the squared distances to
    ///   the mean is not finite. The Python class returns NaN then.
    pub fn new(data: &[f64], variance: f64, mu: f64, prior_variance: f64) -> Result<Self, Error> {
        for (name, value) in [("variance", variance), ("prior_variance", prior_variance)] {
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
        if !(variance + n as f64 * prior_variance).is_finite() {
            return Err(Error::InvalidPrior {
                name: "prior_variance",
                value: prior_variance,
            });
        }
        let log_variance = variance.ln();
        let by_length = (0..=n)
            .map(|m| {
                let m = m as f64;
                let c = variance + m * prior_variance;
                LengthConstants {
                    c,
                    log_norm: -0.5 * (m * LN_2PI + (m - 1.0) * log_variance + c.ln()),
                }
            })
            .collect();
        Ok(Self {
            variance,
            shift_minus_mu: shift - mu,
            prefix,
            by_length,
        })
    }
}

impl SegmentLikelihood for SegmentNormalKnownVariance {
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
            let scatter = (end[1] - before_squares - sum * mean).max(0.0);
            let deviation = mean + self.shift_minus_mu;
            let quadratic = scatter / self.variance + m * (deviation * deviation) / constant.c;
            *slot = constant.log_norm - 0.5 * quadratic;
        }
    }
}
