//! Gamma-Poisson marginal likelihood of a segment of counts.

use crate::error::Error;
use crate::poisson::log_rising_with;
use crate::segment::SegmentLikelihood;

/// `2^53`. A sum of counts that stays below it is exact, because an `f64`
/// holds every integer up to it.
const TOTAL_LIMIT: f64 = 9_007_199_254_740_992.0;

/// Counts with a Poisson rate under a Gamma prior: the counterpart of
/// `offline_likelihoods.Poisson` in the Python package, for a univariate
/// series.
///
/// The counts of a segment are `Poisson(rate)` and the prior is
/// `rate ~ Gamma(alpha, rate = beta)`. After `m` counts with the sum `S` the
/// posterior is `Gamma(alpha + S, beta + m)`, and the marginal likelihood is
/// the prior times the likelihood over the posterior, the identity that
/// Gelman et al. (2013), "Bayesian Data Analysis", 3rd edition, section 2.6,
/// use for the negative-binomial predictive of one count:
///
/// ```text
/// ln p = lgamma(alpha + S) - lgamma(alpha) + alpha ln(beta)
///        - (alpha + S) ln(beta + m) - sum_i ln(x_i!)
/// ```
///
/// The factorials are part of the value, as in the Python class. `S` and
/// the sum of `ln(x_i!)` are differences of prefix sums. The counts are not
/// centered, because the formula needs their sum itself, and the sums are
/// exact: the constructor rejects a series whose counts sum to `2^53`
/// or more.
///
/// The Python class evaluates the formula as written. With a large `alpha`
/// two pairs of its terms are large and their differences are not: at
/// `alpha = 1e6` each term is near `1.3e7`, where two neighboring `f64`
/// values are `1.9e-9` apart. This model takes both differences without the
/// cancellation:
///
/// - `lgamma(alpha + S) - lgamma(alpha)` comes from `log_rising` of the
///   online [`Poisson`](crate::Poisson).
/// - `alpha ln(beta) - (alpha + S) ln(beta + m)` is computed as
///   `-alpha ln(1 + m / beta) - S ln(beta + m)`.
///
/// The two logarithms depend on `m` only and are in a table by length.
///
/// The terms `lgamma(alpha + S)`, `S ln(beta + m)` and the factorials grow
/// like `S ln(S)` and largely cancel, in both implementations. With counts
/// near `1e10` they are near `1e13`, and the log marginal carries their
/// rounding, about `1e-3`.
#[derive(Debug, Clone)]
pub struct SegmentPoisson {
    alpha: f64,
    /// `lgamma(alpha)`.
    lgamma_alpha: f64,
    /// `prefix[k]` holds the sums of `x` and of `ln(x!)` over the first `k`
    /// counts.
    prefix: Vec<[f64; 2]>,
    /// `by_length[m]` holds `ln(beta + m)` and `ln(1 + m / beta)`.
    by_length: Vec<[f64; 2]>,
}

impl SegmentPoisson {
    /// The model of the counts `data` with prior shape `alpha` and prior
    /// rate `beta`, in the order of the online [`Poisson`](crate::Poisson).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidPrior`] unless `alpha` and `beta` are positive and
    ///   finite, and for an `alpha` so large that `alpha ln(1 + n / beta)` is
    ///   not finite. The Python class rejects the
    ///   ones that are not positive, and accepts the rest.
    /// - [`Error::EmptyData`] and [`Error::NonFiniteObservation`].
    /// - [`Error::NotACount`] for an observation that is negative or has a
    ///   fractional part, with its position. The Python class rejects the
    ///   same values without the position.
    /// - [`Error::CountOverflow`] if the counts sum to `2^53` or more.
    ///   The Python class accepts them and rounds the sums.
    pub fn new(data: &[f64], alpha: f64, beta: f64) -> Result<Self, Error> {
        for (name, value) in [("alpha", alpha), ("beta", beta)] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::InvalidPrior { name, value });
            }
        }
        if data.is_empty() {
            return Err(Error::EmptyData);
        }
        let n = data.len();
        let mut prefix = Vec::with_capacity(n + 1);
        let mut sums = [0.0, 0.0];
        prefix.push(sums);
        for (index, &x) in data.iter().enumerate() {
            if !x.is_finite() {
                return Err(Error::NonFiniteObservation { index });
            }
            if x < 0.0 || x.fract() != 0.0 {
                return Err(Error::NotACount { index });
            }
            sums = [sums[0] + x, sums[1] + libm::lgamma(x + 1.0)];
            if sums[0] >= TOTAL_LIMIT {
                return Err(Error::CountOverflow);
            }
            prefix.push(sums);
        }
        let by_length: Vec<[f64; 2]> = (0..=n)
            .map(|m| {
                let m = m as f64;
                let log_rate = (beta + m).ln();
                let ratio = m / beta;
                // The ratio overflows for a subnormal `beta`.
                let log_growth = if ratio.is_finite() {
                    ratio.ln_1p()
                } else {
                    log_rate - beta.ln()
                };
                [log_rate, log_growth]
            })
            .collect();
        // With this product finite, every term of every segment is finite:
        // the sum of the counts is below 2^53.
        if !(alpha * by_length[n][1]).is_finite() {
            return Err(Error::InvalidPrior {
                name: "alpha",
                value: alpha,
            });
        }
        Ok(Self {
            alpha,
            lgamma_alpha: libm::lgamma(alpha),
            prefix,
            by_length,
        })
    }
}

impl SegmentLikelihood for SegmentPoisson {
    fn observations(&self) -> usize {
        self.prefix.len() - 1
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.observations() - start);
        let [before, before_factorials] = self.prefix[start];
        let ends = &self.prefix[start + 1..];
        let constants = &self.by_length[1..];
        for ((slot, end), [log_rate, log_growth]) in out.iter_mut().zip(ends).zip(constants) {
            let total = end[0] - before;
            *slot = log_rising_with(self.alpha, total, || self.lgamma_alpha)
                - self.alpha * log_growth
                - total * log_rate
                - (end[1] - before_factorials);
        }
    }
}
