//! The error type shared by every entry point.

use std::fmt;

/// Why a constructor, an update or an offline recursion was rejected.
///
/// A rejected call changes no detector: one that returns an error from
/// `update` holds the same state as before the call. An offline function
/// that returns an error leaves unspecified values in its output buffers.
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
    /// A hazard given as a table has no value at a run length that an
    /// update reads.
    HazardUndefined {
        /// The first run length without a value.
        run_length: usize,
    },
    /// A prior parameter is outside its domain.
    InvalidPrior {
        /// The parameter name, as in the Python class of the model.
        name: &'static str,
        /// The rejected value.
        value: f64,
    },
    /// A matrix of the prior is not positive definite, in exact arithmetic
    /// or after rounding to the state type.
    NotPositiveDefinite {
        /// The parameter name.
        name: &'static str,
    },
    /// `max_run_length` is 0 or `usize::MAX`. The smallest bound is 1, and
    /// the detector holds `max_run_length + 1` run lengths.
    InvalidMaxRunLength {
        /// The rejected bound.
        value: usize,
    },
    /// The likelihood given to a new detector has absorbed observations.
    UsedLikelihood,
    /// A series has no observation.
    EmptyData,
    /// An observation is NaN or infinite.
    NonFiniteObservation {
        /// Position of the observation: its index in the batch, or the
        /// number of observations the stream had accepted before it.
        index: usize,
    },
    /// An observation does not have as many components as the model.
    ObservationDimension {
        /// Position of the observation, as in `NonFiniteObservation`.
        index: usize,
        /// The number of components of the model.
        expected: usize,
        /// The number of components of the observation.
        got: usize,
    },
    /// An observation of a model of counts is negative or has a fractional
    /// part.
    NotACount {
        /// Position of the observation, as in `NonFiniteObservation`.
        index: usize,
    },
    /// No run length that the detector keeps has a finite, positive
    /// probability after an observation. Two things cause it. The squared
    /// distance to the mean, in units of the scale of the model, overflows the
    /// state type for every run length (for `StudentT` in `f32` with
    /// `beta = 0.1`, a distance of about `1e19`, and less with a smaller
    /// `beta`). Or the hazard is 0, so the run length only grows, and it passes
    /// `max_run_length`. A density below the smallest `f32` does not cause it.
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
    /// The log prior mass of a segment length is NaN or above 0.
    InvalidLengthPrior {
        /// The segment length.
        length: usize,
        /// The rejected log mass.
        value: f64,
    },
    /// The prior on segment lengths puts more than probability 1 on the
    /// lengths `1..observations`.
    LengthPriorMass {
        /// The total mass on those lengths.
        mass: f64,
        /// The number of observations of the series.
        observations: usize,
    },
    /// The prior on segment lengths covers fewer lengths than the series
    /// needs, which is every length below the number of observations.
    LengthPriorTooShort {
        /// The number of lengths the prior covers.
        lengths: usize,
        /// The number of observations of the series.
        observations: usize,
    },
    /// The sum of the squared distances of the observations to their mean
    /// is beyond the range of `f64`.
    ScatterOverflow,
    /// The sum of the squares of the observations is beyond the range of
    /// `f64`, for a model that takes the squares and not the distances to
    /// the mean.
    SquaresOverflow,
    /// A series has no value per observation.
    ZeroDimensions,
    /// The counts of a series sum to `2^53` or more. From there on an `f64`
    /// does not hold every integer, so the count of a segment, a difference
    /// of two prefix sums, would not be exact.
    CountOverflow,
    /// A constant of the row products of the offline changepoint table is
    /// outside its domain.
    InvalidProductSettings,
    /// A slice, of a parameter or for output, has the wrong length.
    BufferLength {
        /// The slice, by the name of its parameter.
        name: &'static str,
        /// The length it needs.
        expected: usize,
        /// The length it has.
        got: usize,
    },
    /// The caller's `interrupt` callback asked the computation to stop.
    Interrupted,
    /// An allocation failed: the transition matrix of the offline table, or
    /// the statistics of a likelihood.
    OutOfMemory {
        /// The size of the allocation that failed.
        bytes: usize,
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
            Error::HazardUndefined { run_length } => {
                write!(f, "the hazard has no value at run length {run_length}")
            }
            Error::InvalidPrior { name, value } => {
                write!(f, "prior parameter {name} is out of range: {value}")
            }
            Error::NotPositiveDefinite { name } => {
                write!(f, "prior parameter {name} is not positive definite")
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
            Error::ObservationDimension {
                index,
                expected,
                got,
            } => write!(
                f,
                "observation {index} has {got} components, and the model has {expected}"
            ),
            Error::NotACount { index } => write!(
                f,
                "observation {index} is not a non-negative integer count"
            ),
            Error::DegeneratePosterior { index } => write!(
                f,
                "no run length has a finite, positive probability after observation {index}"
            ),
            Error::LagOutOfRange { lag, max } => {
                write!(f, "lag must be in [0, {max}], got {lag}")
            }
            Error::InvalidLengthPrior { length, value } => write!(
                f,
                "the log prior mass of segment length {length} must be at most 0 and not NaN, got {value}"
            ),
            Error::LengthPriorMass { mass, observations } => write!(
                f,
                "the prior puts total mass {mass} > 1 on segment lengths 1..{}; it must be a (sub-)probability mass function on lengths",
                observations - 1
            ),
            Error::LengthPriorTooShort {
                lengths,
                observations,
            } => write!(
                f,
                "the prior covers {lengths} segment lengths, and a series of {observations} observations needs {}",
                observations - 1
            ),
            Error::ScatterOverflow => write!(
                f,
                "the squared distances of the observations to their mean overflow float64"
            ),
            Error::SquaresOverflow => {
                write!(f, "the squares of the observations overflow float64")
            }
            Error::ZeroDimensions => {
                write!(f, "data must hold at least one value per observation")
            }
            Error::CountOverflow => write!(
                f,
                "the counts sum to 2^53 or more, where float64 does not hold every integer"
            ),
            Error::InvalidProductSettings => write!(
                f,
                "the block must be positive, and log_range - log_floor must be at most 700"
            ),
            Error::BufferLength {
                name,
                expected,
                got,
            } => write!(f, "{name} must hold {expected} values, got {got}"),
            Error::Interrupted => write!(f, "the computation was interrupted"),
            Error::OutOfMemory { bytes } => write!(f, "could not allocate {bytes} bytes"),
        }
    }
}

impl std::error::Error for Error {}
