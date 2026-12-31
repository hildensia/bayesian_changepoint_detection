//! The prior on segment lengths of the offline model.

use crate::error::Error;
use crate::logspace::log_add_exp;

/// Log mass above which a prior is rejected, for one length and for the
/// total. A proper prior can exceed 0 by rounding.
const LOG_MASS_SLACK: f64 = 1e-12;

/// The prior mass function `g` of a segment length (Fearnhead 2006, section
/// 2), as a table of `ln g(l)` for `l = 1, 2, ...`.
///
/// A table and not a formula, because the Python package evaluates its
/// `prior_function` once per length and hands the values over. `-inf` marks
/// an impossible length. The mass on the lengths below the number of
/// observations must not exceed 1, and the offline functions check it for
/// the series they receive.
#[derive(Debug, Clone, PartialEq)]
pub struct LengthPrior {
    /// `log_mass[l - 1] = ln g(l)`.
    log_mass: Vec<f64>,
}

impl LengthPrior {
    /// A prior from `log_mass[l - 1] = ln g(l)`, for `l = 1..=log_mass.len()`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLengthPrior`] for a value that is NaN or above 0,
    /// the logarithm of probability 1.
    pub fn from_log_mass(log_mass: &[f64]) -> Result<Self, Error> {
        for (index, &value) in log_mass.iter().enumerate() {
            if value.is_nan() || value > LOG_MASS_SLACK {
                return Err(Error::InvalidLengthPrior {
                    length: index + 1,
                    value,
                });
            }
        }
        Ok(Self {
            log_mass: log_mass.to_vec(),
        })
    }

    /// `g(l) = p` for every length `l = 1..=lengths`: `const_prior` of the
    /// Python package. The prior probability of a segmentation then depends
    /// only on its number of changepoints and on the length of its last
    /// segment.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidLengthPrior`] unless `0 < p <= 1`.
    pub fn constant(p: f64, lengths: usize) -> Result<Self, Error> {
        if p.is_nan() || p <= 0.0 {
            return Err(Error::InvalidLengthPrior {
                length: 1,
                value: f64::NAN,
            });
        }
        Self::from_log_mass(&vec![p.ln(); lengths])
    }

    /// The number of lengths the prior covers.
    pub fn lengths(&self) -> usize {
        self.log_mass.len()
    }

    /// `ln g(length)`.
    ///
    /// # Panics
    ///
    /// If `length` is 0 or above [`lengths`](Self::lengths).
    pub fn log_mass(&self, length: usize) -> f64 {
        self.log_mass[length - 1]
    }

    /// `ln g(l)` for `l = 1..observations`, and `ln(1 - G(l))` for
    /// `l = 0..observations`, where `G(l) = g(1) + ... + g(l)`. The second
    /// table is the prior probability that a segment is longer than `l`.
    pub(crate) fn tables(&self, observations: usize) -> Result<(&[f64], Vec<f64>), Error> {
        let needed = observations - 1;
        if self.log_mass.len() < needed {
            return Err(Error::LengthPriorTooShort {
                lengths: self.log_mass.len(),
                observations,
            });
        }
        let log_mass = &self.log_mass[..needed];
        let mut log_survival = Vec::with_capacity(observations);
        let mut cumulative = f64::NEG_INFINITY;
        log_survival.push(0.0);
        for &value in log_mass {
            cumulative = log_add_exp(cumulative, value);
            // Stable up to G = 1, where the result is -inf.
            log_survival.push((-cumulative.min(0.0).exp_m1()).ln());
        }
        if cumulative > LOG_MASS_SLACK {
            return Err(Error::LengthPriorMass {
                mass: cumulative.exp(),
                observations,
            });
        }
        Ok((log_mass, log_survival))
    }
}
