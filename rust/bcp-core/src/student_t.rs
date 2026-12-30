//! Univariate Student-t predictive from a Normal-Gamma prior.

use crate::error::Error;
use crate::likelihood::{Likelihood, Rejection};
use crate::real::Real;

/// Constants of one run length. They depend on the prior and on the run
/// length only, never on the data, so each is computed once.
#[derive(Debug, Clone, Copy)]
struct RunConstants<T> {
    /// `alpha_r + 1/2`, half the degrees of freedom plus one half.
    alpha_plus_half: T,
    /// `kappa_r / (2 (kappa_r + 1))`: scales a squared residual into the
    /// increment of `beta`.
    weight: T,
    /// `1 / (kappa_r + 1)`: the step of the mean toward a new observation.
    gain: T,
    /// `lgamma(alpha_r + 1/2) - lgamma(alpha_r) - ln(2 pi (kappa_r + 1) / kappa_r) / 2`.
    log_norm: T,
}

/// Data-dependent statistics of one run.
#[derive(Debug, Clone, Copy)]
struct RunStatistics<T> {
    /// Posterior mean, relative to the shift.
    mean: T,
    /// Posterior rate of the Gamma on the precision.
    beta: T,
    /// `ln(beta)`, kept so that scoring an observation costs one logarithm.
    ln_beta: T,
}

/// Normal-Gamma model with a Student-t predictive, one posterior per run
/// length. The counterpart of `online_likelihoods.StudentT` in the Python
/// package, with the same parameters in the same order.
///
/// The data are Gaussian with unknown mean and precision. The prior is
/// `precision ~ Gamma(alpha, rate = beta)` and
/// `mean | precision ~ Normal(mu, 1 / (kappa * precision))`.
/// After a run of `r` observations the parameters follow Murphy (2007),
/// "Conjugate Bayesian analysis of the Gaussian distribution", equations
/// 86 to 89, applied one observation at a time:
///
/// ```text
/// kappa' = kappa + 1          mu'   = mu + (x - mu) / (kappa + 1)
/// alpha' = alpha + 1/2        beta' = beta + kappa (x - mu)^2 / (2 (kappa + 1))
/// ```
///
/// The predictive (Murphy, equation 110) is a Student-t with `2 alpha`
/// degrees of freedom, location `mu` and squared scale
/// `beta (kappa + 1) / (alpha kappa)`. With
/// `d = kappa (x - mu)^2 / (2 (kappa + 1))`, the increment of `beta`, its
/// logarithm is
///
/// ```text
/// lgamma(alpha + 1/2) - lgamma(alpha) - ln(2 pi (kappa + 1) / kappa) / 2
///     - ln(beta) / 2 - (alpha + 1/2) ln(1 + d / beta)
/// ```
///
/// `kappa` and `alpha` depend on the run length only, so the first line is
/// a constant per run length, computed once in `f64`.
///
/// Means are kept relative to the first observation. The model is
/// translation-equivariant, and the subtraction is done in `f64` before
/// rounding to `T`, so data near `1e10` keep the precision of data near 0.
#[derive(Debug, Clone)]
pub struct StudentT<T: Real> {
    alpha: f64,
    beta: f64,
    kappa: f64,
    mu: f64,
    /// The first observation, once there is one.
    shift: Option<f64>,
    /// Indexed by run length. At least as long as `statistics`.
    constants: Vec<RunConstants<T>>,
    /// Indexed by run length. Entry 0 is the prior.
    statistics: Vec<RunStatistics<T>>,
}

impl<T: Real> StudentT<T> {
    /// A model with prior parameters `alpha`, `beta`, `kappa` and `mu`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidPrior`] unless `alpha`, `beta` and `kappa` are
    /// positive and finite and `mu` is finite. `beta` must also be positive
    /// and finite after rounding to `T`. The Python class does not check
    /// them and returns NaN densities for such a prior.
    pub fn new(alpha: f64, beta: f64, kappa: f64, mu: f64) -> Result<Self, Error> {
        for (name, value) in [("alpha", alpha), ("beta", beta), ("kappa", kappa)] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(Error::InvalidPrior { name, value });
            }
        }
        let rounded = T::from_f64(beta);
        if !(rounded > T::ZERO && rounded.is_finite()) {
            return Err(Error::InvalidPrior {
                name: "beta",
                value: beta,
            });
        }
        if !mu.is_finite() {
            return Err(Error::InvalidPrior {
                name: "mu",
                value: mu,
            });
        }
        let mut model = Self {
            alpha,
            beta,
            kappa,
            mu,
            shift: None,
            constants: Vec::new(),
            statistics: Vec::new(),
        };
        model.extend_constants(1);
        // The prior mean is relative to a shift that the first observation
        // sets; `prior_statistics` supplies it, and entry 0 is not read
        // before that.
        model.statistics.push(model.prior_statistics(0.0));
        Ok(model)
    }

    /// The posterior mean after a run of `run_length` observations, in the
    /// units of the data. `None` for a run length that is not tracked.
    pub fn posterior_mean(&self, run_length: usize) -> Option<f64> {
        let shift = self.shift.unwrap_or(0.0);
        match run_length {
            0 => Some(self.mu),
            r => self.statistics.get(r).map(|s| s.mean.to_f64() + shift),
        }
    }

    /// The shift for an observation `x`: the first observation the model
    /// absorbed, or `x` itself if it has absorbed none.
    fn shift_for(&self, x: f64) -> f64 {
        self.shift.unwrap_or(x)
    }

    fn prior_statistics(&self, shift: f64) -> RunStatistics<T> {
        RunStatistics {
            mean: T::from_f64(self.mu - shift),
            beta: T::from_f64(self.beta),
            ln_beta: T::from_f64(self.beta.ln()),
        }
    }

    fn extend_constants(&mut self, run_lengths: usize) {
        for r in self.constants.len()..run_lengths {
            let kappa = self.kappa + r as f64;
            let alpha = self.alpha + 0.5 * r as f64;
            let log_norm = libm::lgamma(alpha + 0.5)
                - libm::lgamma(alpha)
                - 0.5 * (2.0 * std::f64::consts::PI * (kappa + 1.0) / kappa).ln();
            self.constants.push(RunConstants {
                alpha_plus_half: T::from_f64(alpha + 0.5),
                weight: T::from_f64(kappa / (2.0 * (kappa + 1.0))),
                gain: T::from_f64(1.0 / (kappa + 1.0)),
                log_norm: T::from_f64(log_norm),
            });
        }
    }
}

impl<T: Real> Default for StudentT<T> {
    /// The defaults of the Python class: `alpha = 0.1`, `beta = 0.1`,
    /// `kappa = 1`, `mu = 0`.
    fn default() -> Self {
        Self::new(0.1, 0.1, 1.0, 0.0).expect("the default prior is valid")
    }
}

impl<T: Real> Likelihood<T> for StudentT<T> {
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
        self.statistics
            .reserve(run_lengths.saturating_sub(self.statistics.len()));
        Ok(())
    }

    fn run_lengths(&self) -> usize {
        self.statistics.len()
    }

    fn log_predictive(&self, x: &f64, out: &mut [T]) {
        debug_assert_eq!(out.len(), self.statistics.len());
        let shift = self.shift_for(*x);
        let x = T::from_f64(*x - shift);
        let prior = self.prior_statistics(shift);
        let runs = std::iter::once(&prior).chain(self.statistics.iter().skip(1));
        for ((slot, run), constants) in out.iter_mut().zip(runs).zip(&self.constants) {
            let residual = x - run.mean;
            let increment = residual * residual * constants.weight;
            *slot = constants.log_norm
                - T::from_f64(0.5) * run.ln_beta
                - constants.alpha_plus_half * (increment / run.beta).ln_1p();
        }
    }

    fn absorb(&mut self, x: &f64, limit: usize) {
        let shift = self.shift_for(*x);
        self.shift = Some(shift);
        let x = T::from_f64(*x - shift);
        let prior = self.prior_statistics(shift);
        self.statistics[0] = prior;

        let kept = (self.statistics.len() + 1).min(limit);
        self.extend_constants(kept);
        self.statistics.resize(kept, prior);
        // Downward, so that each run is read before it is overwritten.
        for r in (0..kept - 1).rev() {
            let run = self.statistics[r];
            let constants = self.constants[r];
            let residual = x - run.mean;
            let beta = run.beta + residual * residual * constants.weight;
            self.statistics[r + 1] = RunStatistics {
                mean: run.mean + residual * constants.gain,
                beta,
                ln_beta: beta.ln(),
            };
        }
    }
}
