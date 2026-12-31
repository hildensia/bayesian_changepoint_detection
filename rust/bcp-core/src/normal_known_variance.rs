//! Normal predictive from a Normal prior on the mean, with a known variance.

use crate::error::Error;
use crate::likelihood::{Likelihood, Rejection};
use crate::real::Real;

/// Constants of one run length. The posterior variance of the mean depends
/// on the prior and on the run length only, never on the data, so each is
/// computed once.
#[derive(Debug, Clone, Copy)]
struct RunConstants<T> {
    /// `-(ln(2 pi) + ln(v_r + variance)) / 2`.
    log_norm: T,
    /// `1 / (2 (v_r + variance))`: scales a squared residual.
    half_precision: T,
    /// `v_(r + 1) / variance`: the step of the mean toward a new observation.
    gain: T,
    /// `v_(r + 1) / v_r`, which is `1 - gain`: the share of the old mean in
    /// the new one.
    retain: T,
}

/// Normal model with known variance and a Normal prior on its mean, one
/// posterior per run length. The counterpart of
/// `online_likelihoods.NormalKnownVariance` in the Python package, with the
/// same parameters in the same order.
///
/// The data are `Normal(mean, variance)` and the prior is
/// `mean ~ Normal(mu, prior_variance)`. After a run of `r` observations the
/// mean has the posterior `Normal(mu_r, v_r)` of Murphy (2007), "Conjugate
/// Bayesian analysis of the Gaussian distribution", equations 20 and 24. For
/// one more observation `x`:
///
/// ```text
/// v' = 1 / (1 / v + 1 / variance)        mu' = v' (mu / v + x / variance)
/// ```
///
/// so `v_r = 1 / (1 / prior_variance + r / variance)`, and the mean moves by
/// `mu' = mu + (v' / variance) (x - mu)`, which is also
/// `mu' = x + (v' / v) (mu - x)`. The predictive (Murphy, equation
/// 36) is `Normal(mu_r, v_r + variance)`, with the logarithm
///
/// ```text
/// -(ln(2 pi) + ln(v_r + variance)) / 2 - (x - mu_r)^2 / (2 (v_r + variance))
/// ```
///
/// `v_r` is a constant per run length, computed once in `f64`. The state of
/// a run is its mean alone.
///
/// Means are kept relative to the first observation, as in
/// [`StudentT`](crate::StudentT): the subtraction is done in `f64` before
/// rounding to `T`. With `mu` near the data, data near `1e10` keep the
/// precision of data near 0. With `mu` far from them, the log densities of
/// the short runs are large, and `T` rounds them: at a distance of `1e6`
/// standard deviations they are near `1e11`, where two neighboring `f32`
/// values are 8192 apart.
#[derive(Debug, Clone)]
pub struct NormalKnownVariance<T: Real> {
    variance: f64,
    mu: f64,
    prior_variance: f64,
    /// The first observation, once there is one.
    shift: Option<f64>,
    /// Indexed by run length. At least as long as `means`.
    constants: Vec<RunConstants<T>>,
    /// The posterior mean of each run length, relative to the shift. Entry
    /// 0 is the prior.
    means: Vec<T>,
}

impl<T: Real> NormalKnownVariance<T> {
    /// A model with observation variance `variance`, prior mean `mu` and
    /// prior variance `prior_variance` of the mean.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidPrior`] unless `variance` and `prior_variance` are
    /// positive and finite and `mu` is finite. `1 / (2 variance)` and
    /// `1 / (2 (prior_variance + variance))` must also be positive and
    /// finite after rounding to `T`. The Python class rejects a variance
    /// that is not positive, and accepts an infinite one and a `mu` that is
    /// not finite.
    pub fn new(variance: f64, mu: f64, prior_variance: f64) -> Result<Self, Error> {
        let positive = |value: f64| value > 0.0 && value.is_finite();
        let representable = |value: f64| {
            let rounded = T::from_f64(value);
            rounded > T::ZERO && rounded.is_finite()
        };
        // The predictive variance goes from `prior_variance + variance` at
        // run length 0 down to `variance`.
        for (name, value, half_precision) in [
            ("variance", variance, 0.5 / variance),
            (
                "prior_variance",
                prior_variance,
                0.5 / (prior_variance + variance),
            ),
        ] {
            if !(positive(value) && representable(half_precision)) {
                return Err(Error::InvalidPrior { name, value });
            }
        }
        if !mu.is_finite() {
            return Err(Error::InvalidPrior {
                name: "mu",
                value: mu,
            });
        }
        let mut model = Self {
            variance,
            mu,
            prior_variance,
            shift: None,
            constants: Vec::new(),
            means: Vec::new(),
        };
        model.extend_constants(1);
        // The prior mean is relative to a shift that the first observation
        // sets, and entry 0 is not read before that.
        model.means.push(T::ZERO);
        Ok(model)
    }

    /// The posterior mean after a run of `run_length` observations, in the
    /// units of the data. `None` for a run length that is not tracked.
    pub fn posterior_mean(&self, run_length: usize) -> Option<f64> {
        let shift = self.shift.unwrap_or(0.0);
        match run_length {
            0 => Some(self.mu),
            r => self.means.get(r).map(|mean| mean.to_f64() + shift),
        }
    }

    /// The shift for an observation `x`: the first observation the model
    /// absorbed, or `x` itself if it has absorbed none.
    fn shift_for(&self, x: f64) -> f64 {
        self.shift.unwrap_or(x)
    }

    /// `v_r`, the posterior variance of the mean after `run_length`
    /// observations.
    fn posterior_variance(&self, run_length: usize) -> f64 {
        1.0 / (1.0 / self.prior_variance + run_length as f64 / self.variance)
    }

    fn extend_constants(&mut self, run_lengths: usize) {
        for r in self.constants.len()..run_lengths {
            let predictive_variance = self.posterior_variance(r) + self.variance;
            let log_norm = -0.5 * ((2.0 * std::f64::consts::PI).ln() + predictive_variance.ln());
            self.constants.push(RunConstants {
                log_norm: T::from_f64(log_norm),
                half_precision: T::from_f64(0.5 / predictive_variance),
                gain: T::from_f64(self.posterior_variance(r + 1) / self.variance),
                retain: T::from_f64(self.posterior_variance(r + 1) / self.posterior_variance(r)),
            });
        }
    }
}

impl<T: Real> Default for NormalKnownVariance<T> {
    /// The defaults of the Python class: `variance = 1`, `mu = 0`,
    /// `prior_variance = 1`.
    fn default() -> Self {
        Self::new(1.0, 0.0, 1.0).expect("the default prior is valid")
    }
}

impl<T: Real> Likelihood<T> for NormalKnownVariance<T> {
    type Observation = f64;

    fn check(&self, x: &f64) -> Result<(), Rejection> {
        if x.is_finite() {
            Ok(())
        } else {
            Err(Rejection::NonFinite)
        }
    }

    fn reserve(&mut self, run_lengths: usize) -> Result<(), Error> {
        self.extend_constants(run_lengths);
        self.means
            .reserve(run_lengths.saturating_sub(self.means.len()));
        Ok(())
    }

    fn run_lengths(&self) -> usize {
        self.means.len()
    }

    fn log_predictive(&self, x: &f64, out: &mut [T]) {
        debug_assert_eq!(out.len(), self.means.len());
        let shift = self.shift_for(*x);
        let x = T::from_f64(*x - shift);
        let prior = T::from_f64(self.mu - shift);
        let means = std::iter::once(&prior).chain(self.means.iter().skip(1));
        for ((slot, &mean), constants) in out.iter_mut().zip(means).zip(&self.constants) {
            let residual = x - mean;
            *slot = constants.log_norm - residual * residual * constants.half_precision;
        }
    }

    fn absorb(&mut self, x: &f64, limit: usize) {
        let shift = self.shift_for(*x);
        self.shift = Some(shift);
        let x = T::from_f64(*x - shift);
        let prior = T::from_f64(self.mu - shift);
        self.means[0] = prior;

        let kept = (self.means.len() + 1).min(limit);
        self.extend_constants(kept);
        self.means.resize(kept, prior);
        // Downward, so that each run is read before it is overwritten.
        for r in (0..kept - 1).rev() {
            let mean = self.means[r];
            let constants = self.constants[r];
            // Two forms of one update. Each multiplies by the smaller of
            // `gain` and `retain`, because the larger one rounds to 1 in `T`
            // when the other is below the spacing of `T` at 1.
            self.means[r + 1] = if constants.gain <= constants.retain {
                mean + (x - mean) * constants.gain
            } else {
                x + (mean - x) * constants.retain
            };
        }
    }
}
