//! Negative-binomial predictive from a Gamma prior on a Poisson rate.

use crate::error::Error;
use crate::likelihood::{Likelihood, Rejection};
use crate::real::Real;

/// Constants of one run length. The rate `beta_r = beta + r` of the Gamma
/// posterior depends on the prior and on the run length only.
#[derive(Debug, Clone, Copy)]
struct RunConstants {
    /// `ln(beta_r / (beta_r + 1))`.
    log_odds: f64,
    /// `ln(beta_r + 1)`.
    log_rate_plus_one: f64,
}

/// Poisson model with a Gamma prior on its rate, one posterior per run
/// length. The counterpart of `online_likelihoods.Poisson` in the Python
/// package, with the same parameters in the same order.
///
/// The data are counts with `x ~ Poisson(rate)`, and the prior is
/// `rate ~ Gamma(alpha, rate = beta)`. After one more count `x` the
/// posterior is `Gamma(alpha + x, beta + 1)`, and the predictive of the next
/// count is negative binomial (Gelman et al. 2013, "Bayesian Data Analysis",
/// 3rd edition, section 2.6):
///
/// ```text
/// p(x) = Gamma(alpha + x) / (Gamma(alpha) x!)
///        (beta / (beta + 1))^alpha (1 / (beta + 1))^x
/// ```
///
/// Its logarithm is
///
/// ```text
/// lgamma(alpha + x) - lgamma(alpha) - lgamma(x + 1)
///     + alpha ln(beta / (beta + 1)) - x ln(beta + 1)
/// ```
///
/// The state of a run is `alpha_r`, the prior `alpha` plus the sum of the
/// last `r` counts. It is an `f64` whatever `T` is, and so is the arithmetic
/// of the density, which is rounded to `T` at the end. The two `lgamma`
/// terms grow like `alpha ln(alpha)` and their difference does not, so in
/// `f32` the difference loses its digits: at `alpha = 5e4` each term is near
/// `5e5`, where two neighboring `f32` values are 0.03 apart. The Python
/// class computes them in float32. [`log_rising`] computes the difference.
#[derive(Debug, Clone)]
pub struct Poisson<T: Real> {
    alpha: f64,
    beta: f64,
    /// Indexed by run length. At least as long as `shapes`.
    constants: Vec<RunConstants>,
    /// `alpha_r` of each run length. Entry 0 is the prior.
    shapes: Vec<f64>,
    state: std::marker::PhantomData<T>,
}

/// Up to this count, [`log_rising`] multiplies the factors.
const PRODUCT_COUNTS: f64 = 16.0;

/// From this shape on, [`log_rising`] uses Stirling's series.
const STIRLING_SHAPE: f64 = 1e3;

/// `lgamma(shape + count) - lgamma(shape)` for a count `0, 1, 2, ...`,
/// without the cancellation of that difference.
///
/// - The ratio of the two Gamma functions is the product
///   `shape (shape + 1) ... (shape + count - 1)`. For a small count the
///   logarithm of that product costs less than two `lgamma` calls. With
///   `shape` below `1e18` the product of 16 factors is below `1e289`, inside
///   `f64`.
/// - For a large shape the two `lgamma` values are large and their
///   difference is not, so the difference of two Stirling series is taken
///   term by term (Abramowitz and Stegun 1964, equation 6.1.41):
///   `lgamma(z) = (z - 1/2) ln(z) - z + ln(2 pi) / 2 + 1 / (12 z) - ...`.
///   The first term left out is below `1 / (360 shape^3)`, which is `3e-12`
///   at a shape of `1e3`.
/// - Otherwise the shape is below `1e3` and the count is above 16. The
///   difference of the two `lgamma` values is then more than a sixtieth of
///   the larger one, so it loses at most two digits.
pub(crate) fn log_rising(shape: f64, count: f64) -> f64 {
    log_rising_with(shape, count, || libm::lgamma(shape))
}

/// [`log_rising`] for a caller that has `lgamma(shape)`: the offline model
/// takes the difference for one shape and many counts.
pub(crate) fn log_rising_with(shape: f64, count: f64, lgamma_shape: impl FnOnce() -> f64) -> f64 {
    if count <= PRODUCT_COUNTS && shape < 1e18 {
        let mut product = 1.0;
        let mut factor = shape;
        for _ in 0..count as u32 {
            product *= factor;
            factor += 1.0;
        }
        product.ln()
    } else if shape >= STIRLING_SHAPE {
        let sum = shape + count;
        (shape - 0.5) * (count / shape).ln_1p()
            + count * (sum.ln() - 1.0)
            + (1.0 / sum - 1.0 / shape) / 12.0
    } else {
        libm::lgamma(shape + count) - lgamma_shape()
    }
}

impl<T: Real> Poisson<T> {
    /// A model with prior shape `alpha` and prior rate `beta`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidPrior`] unless `alpha` and `beta` are positive and
    /// finite. The Python class rejects the ones that are not positive, and
    /// accepts an infinite one.
    pub fn new(alpha: f64, beta: f64) -> Result<Self, Error> {
        for (name, value) in [("alpha", alpha), ("beta", beta)] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::InvalidPrior { name, value });
            }
        }
        let mut model = Self {
            alpha,
            beta,
            constants: Vec::new(),
            shapes: vec![alpha],
            state: std::marker::PhantomData,
        };
        model.extend_constants(1);
        Ok(model)
    }

    /// The posterior mean of the rate after a run of `run_length` counts,
    /// `alpha_r / beta_r`. `None` for a run length that is not tracked.
    pub fn posterior_mean(&self, run_length: usize) -> Option<f64> {
        self.shapes
            .get(run_length)
            .map(|shape| shape / (self.beta + run_length as f64))
    }

    fn extend_constants(&mut self, run_lengths: usize) {
        for r in self.constants.len()..run_lengths {
            let rate = self.beta + r as f64;
            self.constants.push(RunConstants {
                log_odds: -(1.0 / rate).ln_1p(),
                log_rate_plus_one: rate.ln_1p(),
            });
        }
    }
}

impl<T: Real> Default for Poisson<T> {
    /// The defaults of the Python class: `alpha = 1`, `beta = 1`.
    fn default() -> Self {
        Self::new(1.0, 1.0).expect("the default prior is valid")
    }
}

impl<T: Real> Likelihood<T> for Poisson<T> {
    type Observation = f64;

    fn check(&self, x: &f64) -> Result<(), Rejection> {
        if !x.is_finite() {
            Err(Rejection::NonFinite)
        } else if *x < 0.0 || x.fract() != 0.0 {
            Err(Rejection::NotACount)
        } else {
            Ok(())
        }
    }

    fn reserve(&mut self, run_lengths: usize) -> Result<(), Error> {
        self.extend_constants(run_lengths);
        self.shapes
            .reserve(run_lengths.saturating_sub(self.shapes.len()));
        Ok(())
    }

    fn run_lengths(&self) -> usize {
        self.shapes.len()
    }

    fn log_predictive(&self, x: &f64, out: &mut [T]) {
        debug_assert_eq!(out.len(), self.shapes.len());
        let x = *x;
        let log_factorial = libm::lgamma(x + 1.0);
        for ((slot, &shape), constants) in out.iter_mut().zip(&self.shapes).zip(&self.constants) {
            *slot = T::from_f64(
                log_rising(shape, x) - log_factorial + shape * constants.log_odds
                    - x * constants.log_rate_plus_one,
            );
        }
    }

    fn absorb(&mut self, x: &f64, limit: usize) {
        let kept = (self.shapes.len() + 1).min(limit);
        self.extend_constants(kept);
        self.shapes.resize(kept, self.alpha);
        // Downward, so that each run is read before it is overwritten.
        for r in (0..kept - 1).rev() {
            self.shapes[r + 1] = self.shapes[r] + x;
        }
        self.shapes[0] = self.alpha;
    }
}
