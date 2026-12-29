//! The error type shared by every entry point.

use std::fmt;

/// Why a constructor or an update was rejected.
///
/// A rejected call changes nothing: a detector that returns an error from
/// `update` holds the same state as before the call.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// `lam` of a constant hazard is below 1 or NaN. The hazard `1 / lam`
    /// is a probability.
    InvalidHazardRate {
        /// The rejected expected run length.
        lam: f64,
    },
    /// A hazard returned a value outside `[0, 1]`, or NaN.
    HazardOutOfRange {
        /// The run length the hazard was evaluated at.
        run_length: usize,
        /// The value it returned.
        value: f64,
    },
    /// A prior parameter is outside its domain.
    InvalidPrior {
        /// The parameter name, as in the Python `StudentT`.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// `max_run_length` is 0 or `usize::MAX`. The smallest bound is 1, and
    /// the detector holds `max_run_length + 1` run lengths.
    InvalidMaxRunLength {
        /// The rejected bound.
        value: usize,
    },
    /// The likelihood given to a new detector has absorbed observations.
    UsedLikelihood,
    /// The batch function received no observation.
    EmptyData,
    /// An observation is NaN or infinite.
    NonFiniteObservation {
        /// Position of the observation: its index in the batch, or the
        /// number of observations the stream had accepted before it.
        index: usize,
    },
    /// No run length has a finite, nonzero predictive density for an
    /// observation, so the posterior after it is undefined. This needs
    /// arithmetic overflow in the statistics (in `f32`, observations about
    /// `1e19` apart). A density that is only very small is handled.
    DegeneratePosterior {
        /// Position of the observation, as in `NonFiniteObservation`.
        index: usize,
    },
    /// A lag beyond the run lengths the posterior holds.
    LagOutOfRange {
        /// The requested lag.
        lag: usize,
        /// The largest valid lag.
        max: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidHazardRate { lam } => write!(
                f,
                "lam must be at least 1 (the hazard 1/lam is a probability), got {lam}"
            ),
            Error::HazardOutOfRange { run_length, value } => write!(
                f,
                "the hazard at run length {run_length} must be a probability in [0, 1], got {value}"
            ),
            Error::InvalidPrior { name, value } => {
                write!(f, "prior parameter {name} is out of range: {value}")
            }
            Error::InvalidMaxRunLength { value } => write!(
                f,
                "max_run_length must be at least 1 and below usize::MAX, got {value}"
            ),
            Error::UsedLikelihood => write!(
                f,
                "the likelihood has absorbed observations; a detector needs a fresh one"
            ),
            Error::EmptyData => write!(f, "data must contain at least one observation"),
            Error::NonFiniteObservation { index } => write!(
                f,
                "observation {index} is NaN or Inf; remove or impute it first"
            ),
            Error::DegeneratePosterior { index } => write!(
                f,
                "observation {index} has no finite predictive density under any run length"
            ),
            Error::LagOutOfRange { lag, max } => {
                write!(f, "lag must be in [0, {max}], got {lag}")
            }
        }
    }
}

impl std::error::Error for Error {}
