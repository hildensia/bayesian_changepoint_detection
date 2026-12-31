//! Hazard functions: the prior probability that a run ends.

use crate::error::Error;
use crate::real::Real;

/// The prior probability that a segment ends, given how long it has run.
///
/// `probability(r)` is `H(r)` of Adams and MacKay (2007), section 2.1: the
/// probability that a segment holding `r` observations ends with the next
/// one. The detector evaluates it once per run length, in increasing order,
/// and rejects a value outside `[0, 1]` with [`Error::HazardOutOfRange`].
pub trait Hazard {
    /// `H(run_length)`, a probability.
    fn probability(&self, run_length: usize) -> f64;

    /// The number of run lengths, from 0 on, that the hazard has a value
    /// for, or `None` if it has one for every run length. The detector does
    /// not call [`probability`](Self::probability) beyond them, and an
    /// update that needs a further value fails with
    /// [`Error::HazardUndefined`].
    fn run_lengths(&self) -> Option<usize> {
        None
    }
}

/// The same hazard `1 / lam` at every run length.
///
/// Segment lengths are then geometric with mean `lam`. This is
/// `constant_hazard(lam, r)` of the Python package, with the same domain:
/// `lam >= 1`, and `lam = inf` gives hazard 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantHazard {
    probability: f64,
}

impl ConstantHazard {
    /// A constant hazard with expected run length `lam`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidHazardRate`] if `lam` is below 1 or NaN.
    pub fn new(lam: f64) -> Result<Self, Error> {
        // `!(lam >= 1)` and not `lam < 1`, so that NaN is rejected too.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(lam >= 1.0) {
            return Err(Error::InvalidHazardRate { lam });
        }
        Ok(Self {
            probability: 1.0 / lam,
        })
    }
}

impl Hazard for ConstantHazard {
    fn probability(&self, _run_length: usize) -> f64 {
        self.probability
    }
}

/// A table of hazards: `table[r]` is `H(r)`.
///
/// This is how a hazard that is not constant reaches the detector, for
/// example one that the caller evaluated in another language. A series of
/// `n` observations reads the run lengths `0..n`, and a detector with
/// `max_run_length = k` the run lengths `0..=k`. The detector checks each
/// value when it first reads it, as for every hazard.
impl Hazard for [f64] {
    fn probability(&self, run_length: usize) -> f64 {
        self[run_length]
    }

    fn run_lengths(&self) -> Option<usize> {
        Some(self.len())
    }
}

/// A table that can grow while a detector owns it, through
/// [`OnlineDetector::hazard_mut`](crate::OnlineDetector::hazard_mut).
impl Hazard for Vec<f64> {
    fn probability(&self, run_length: usize) -> f64 {
        self[run_length]
    }

    fn run_lengths(&self) -> Option<usize> {
        Some(self.len())
    }
}

impl<H: Hazard + ?Sized> Hazard for &H {
    fn probability(&self, run_length: usize) -> f64 {
        (**self).probability(run_length)
    }

    fn run_lengths(&self) -> Option<usize> {
        (**self).run_lengths()
    }
}

/// `ln H(r)` and `ln(1 - H(r))` at the run lengths a recursion has read.
#[derive(Debug)]
pub(crate) struct LogHazard<T> {
    /// `ln H(r)`, indexed by run length.
    pub(crate) end: Vec<T>,
    /// `ln(1 - H(r))`, indexed by run length.
    pub(crate) survival: Vec<T>,
}

impl<T: Real> LogHazard<T> {
    pub(crate) fn new() -> Self {
        Self {
            end: Vec::new(),
            survival: Vec::new(),
        }
    }

    /// Evaluates `hazard` for the run lengths up to `run_lengths - 1` that
    /// have no value yet.
    ///
    /// # Errors
    ///
    /// [`Error::HazardUndefined`] at a run length past the end of a table,
    /// and [`Error::HazardOutOfRange`] for a value that is no probability.
    /// The values before it are kept.
    pub(crate) fn extend<H: Hazard>(
        &mut self,
        hazard: &H,
        run_lengths: usize,
    ) -> Result<(), Error> {
        for run_length in self.end.len()..run_lengths {
            if hazard
                .run_lengths()
                .is_some_and(|defined| run_length >= defined)
            {
                return Err(Error::HazardUndefined { run_length });
            }
            let value = hazard.probability(run_length);
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::HazardOutOfRange { run_length, value });
            }
            self.end.push(T::from_f64(value.ln()));
            self.survival.push(T::from_f64((-value).ln_1p()));
        }
        Ok(())
    }
}
