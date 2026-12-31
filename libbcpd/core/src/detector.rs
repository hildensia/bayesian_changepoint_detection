//! The run-length recursion, one observation at a time.

use crate::error::Error;
use crate::hazard::Hazard;
use crate::likelihood::Likelihood;
use crate::real::Real;

/// The largest number of run lengths that [`OnlineDetector::new`] allocates.
/// A caller may pass a bound far above any run length it expects, and memory
/// for all of it may not exist.
const PREALLOCATED_RUN_LENGTHS: usize = 1 << 16;

/// Bayesian online changepoint detection (Adams and MacKay 2007), fed one
/// observation at a time. The counterpart of `OnlineChangepointDetector`
/// in the Python package.
///
/// After `t` observations the detector holds the posterior over the current
/// run length, the number of observations since the last changepoint. That
/// vector is column `t` of the matrix `R` that
/// [`online_changepoint_detection`](crate::online_changepoint_detection)
/// returns. Before any observation it is `[1]`: run length 0 with
/// probability 1.
///
/// The update for an observation `x`, with posterior `P(r)`, predictive
/// density `p(x | r)` and hazard `H(r)` (algorithm 1 of the paper):
///
/// ```text
/// P'(r + 1) = P(r) p(x | r) (1 - H(r))
/// P'(0)     = sum over r of P(r) p(x | r) H(r)
/// ```
///
/// and `P'` is then divided by its sum. The detector does this on
/// logarithms: products are sums, the sum over `r` is a log-sum-exp. A
/// predictive density far below the smallest float therefore costs no
/// precision.
///
/// With `max_run_length = Some(k)` only run lengths `0..=k` are kept:
/// after each update the longer ones are dropped and the rest is
/// renormalized. The result is exact for the first `k` observations. After
/// them it is the posterior given that no run length exceeded `k`.
/// [`new`](Self::new) then allocates every buffer, `k + 1` entries each,
/// and [`update`](Self::update) allocates nothing, except for a
/// `MultivariateT` above 16 dimensions. Above
/// `k = 65_535`, `new` allocates 65,536 entries and the buffers grow with
/// the run.
///
/// The detector is not `Clone`: a clone of a `Vec` keeps no spare capacity,
/// so the clone would allocate in `update`.
#[derive(Debug)]
pub struct OnlineDetector<T: Real, H: Hazard, L: Likelihood<T>> {
    hazard: H,
    likelihood: L,
    max_run_length: Option<usize>,
    observations: usize,
    /// `ln H(r)` and `ln(1 - H(r))`, indexed by run length.
    log_hazard: Vec<T>,
    log_survival: Vec<T>,
    /// The state: `ln P(r)`, and `P(r)` for callers.
    log_posterior: Vec<T>,
    posterior: Vec<T>,
    map_run_length: usize,
    /// Work space of one update. The next posterior is built here and
    /// swapped in only when it is valid.
    next_log_posterior: Vec<T>,
    next_posterior: Vec<T>,
    terms: Vec<T>,
}

impl<T: Real, H: Hazard, L: Likelihood<T>> OnlineDetector<T, H, L> {
    /// A detector that has seen no observation.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidMaxRunLength`] if `max_run_length` is `Some(0)` or
    /// `Some(usize::MAX)`, [`Error::UsedLikelihood`] if `likelihood` has
    /// absorbed observations, [`Error::HazardOutOfRange`] if the hazard
    /// is not a probability at run length 0 or, with a bound, at any run
    /// length that `new` allocates, and [`Error::OutOfMemory`] if the
    /// likelihood cannot allocate its statistics.
    pub fn new(hazard: H, likelihood: L, max_run_length: Option<usize>) -> Result<Self, Error> {
        if let Some(value @ (0 | usize::MAX)) = max_run_length {
            return Err(Error::InvalidMaxRunLength { value });
        }
        if likelihood.run_lengths() != 1 {
            return Err(Error::UsedLikelihood);
        }
        let mut detector = Self {
            hazard,
            likelihood,
            max_run_length,
            observations: 0,
            log_hazard: Vec::new(),
            log_survival: Vec::new(),
            log_posterior: vec![T::ZERO],
            posterior: vec![T::ONE],
            map_run_length: 0,
            next_log_posterior: Vec::new(),
            next_posterior: Vec::new(),
            terms: Vec::new(),
        };
        let run_lengths = max_run_length.map_or(1, |k| (k + 1).min(PREALLOCATED_RUN_LENGTHS));
        detector.prepare(run_lengths, run_lengths)?;
        Ok(detector)
    }

    /// Allocates for `additional` more observations, so that the updates
    /// for them do not reallocate. With a bound below 65,536 the buffers are
    /// already complete.
    ///
    /// # Errors
    ///
    /// [`Error::HazardOutOfRange`] if the hazard is not a probability at a
    /// run length that the updates for those observations read.
    /// [`Error::OutOfMemory`] if the likelihood cannot allocate its
    /// statistics.
    pub fn reserve(&mut self, additional: usize) -> Result<(), Error> {
        // The last of those updates starts from one run length fewer than
        // it ends with, and reads the hazard for the ones it starts from.
        let reachable = self.log_posterior.len().saturating_add(additional);
        self.prepare(
            reachable.min(self.limit()),
            (reachable - 1).min(self.limit()),
        )
    }

    /// Processes one observation and returns the new run-length posterior,
    /// which is also [`run_length_posterior`](Self::run_length_posterior).
    ///
    /// # Errors
    ///
    /// [`Error::NonFiniteObservation`] for a NaN or infinite observation,
    /// [`Error::ObservationDimension`] for one with a wrong number of
    /// components, [`Error::NotACount`] for one that a model of counts
    /// does not take, [`Error::DegeneratePosterior`] if no run length keeps a
    /// finite, positive probability, [`Error::HazardOutOfRange`] if the
    /// hazard is not a probability at the run length this observation
    /// reaches, and [`Error::OutOfMemory`] if the likelihood cannot allocate
    /// one more run length. The detector is unchanged after an error.
    pub fn update(&mut self, x: &L::Observation) -> Result<&[T], Error> {
        let index = self.observations;
        self.likelihood.check(x).map_err(|why| why.at(index))?;
        let tracked = self.log_posterior.len();
        let kept = (tracked + 1).min(self.limit());
        self.extend_hazard(tracked)?;
        self.likelihood.reserve(kept)?;

        self.terms.resize(tracked, T::ZERO);
        self.likelihood.log_predictive(x, &mut self.terms);
        // The posterior is normalized below, so only the differences of the
        // log densities count. Without the subtraction, densities near
        // `-1e10` absorb the hazard terms, which are below the spacing of
        // `f32` there.
        let largest = self
            .terms
            .iter()
            .fold(T::NEG_INFINITY, |a, &b| if b > a { b } else { a });
        if largest.is_finite() {
            for term in &mut self.terms {
                *term = *term - largest;
            }
        }
        self.next_log_posterior.resize(kept, T::NEG_INFINITY);
        self.next_posterior.resize(kept, T::ZERO);

        // Growth fills entries 1.., and `terms` becomes the changepoint
        // terms ln P(r) + ln p(x | r) + ln H(r).
        let mut peak = T::NEG_INFINITY;
        for r in 0..tracked {
            let joint = self.log_posterior[r] + self.terms[r];
            if r + 1 < kept {
                self.next_log_posterior[r + 1] = joint + self.log_survival[r];
            }
            let term = joint + self.log_hazard[r];
            self.terms[r] = term;
            if term > peak {
                peak = term;
            }
        }
        self.next_log_posterior[0] = if peak > T::NEG_INFINITY {
            let sum: f64 = self.terms.iter().map(|&v| (v - peak).exp().to_f64()).sum();
            peak + T::from_f64(sum.ln())
        } else {
            T::NEG_INFINITY
        };

        // Normalize. The exponentials of the log-sum-exp are the
        // probabilities up to the factor `1 / sum`.
        let mut peak = T::NEG_INFINITY;
        let mut map_run_length = 0;
        for (r, &value) in self.next_log_posterior.iter().enumerate() {
            if value > peak {
                peak = value;
                map_run_length = r;
            }
        }
        let mut sum = 0.0_f64;
        for (probability, &value) in self.next_posterior.iter_mut().zip(&self.next_log_posterior) {
            *probability = (value - peak).exp();
            sum += probability.to_f64();
        }
        let log_sum = T::from_f64(sum.ln());
        // A NaN or +inf entry, or no entry above -inf, makes this fail.
        if !(peak + log_sum).is_finite() {
            return Err(Error::DegeneratePosterior { index });
        }
        let scale = T::from_f64(1.0 / sum);
        for (probability, value) in self
            .next_posterior
            .iter_mut()
            .zip(&mut self.next_log_posterior)
        {
            *probability = *probability * scale;
            *value = *value - peak - log_sum;
        }

        std::mem::swap(&mut self.log_posterior, &mut self.next_log_posterior);
        std::mem::swap(&mut self.posterior, &mut self.next_posterior);
        self.map_run_length = map_run_length;
        self.likelihood.absorb(x, self.limit());
        self.observations += 1;
        Ok(&self.posterior)
    }

    /// The number of observations processed so far (`t` in Python).
    pub fn observations(&self) -> usize {
        self.observations
    }

    /// The bound on the run length, if there is one.
    pub fn max_run_length(&self) -> Option<usize> {
        self.max_run_length
    }

    /// `P(run length = r | observations so far)` for `r = 0, 1, ...`.
    ///
    /// Its length is `observations() + 1`, or `max_run_length + 1` once the
    /// bound is reached.
    pub fn run_length_posterior(&self) -> &[T] {
        &self.posterior
    }

    /// The logarithm of [`run_length_posterior`](Self::run_length_posterior).
    /// It stays finite where the probability rounds to 0.
    pub fn log_run_length_posterior(&self) -> &[T] {
        &self.log_posterior
    }

    /// The most probable current run length. The smallest one on a tie.
    pub fn map_run_length(&self) -> usize {
        self.map_run_length
    }

    /// The probability that a new segment started `lag` observations ago,
    /// `P(run length = lag)`.
    ///
    /// `lag = 0` carries no information under a constant hazard. Use
    /// `lag >= 1`.
    ///
    /// # Errors
    ///
    /// [`Error::LagOutOfRange`] if the posterior holds no run length `lag`.
    pub fn changepoint_probability(&self, lag: usize) -> Result<T, Error> {
        self.posterior
            .get(lag)
            .copied()
            .ok_or(Error::LagOutOfRange {
                lag,
                max: self.posterior.len() - 1,
            })
    }

    /// The likelihood model, for inspection.
    pub fn likelihood(&self) -> &L {
        &self.likelihood
    }

    /// The hazard, to extend one that is a table. The detector reads the
    /// hazard once per run length, so a change at a run length that it has
    /// read has no effect.
    pub fn hazard_mut(&mut self) -> &mut H {
        &mut self.hazard
    }

    /// The largest number of run lengths the posterior may hold.
    fn limit(&self) -> usize {
        self.max_run_length.map_or(usize::MAX, |k| k + 1)
    }

    /// Makes every buffer ready for a posterior over `run_lengths` run
    /// lengths, and evaluates the hazard for the first `hazard_values`.
    fn prepare(&mut self, run_lengths: usize, hazard_values: usize) -> Result<(), Error> {
        // Reading ahead only saves work in `update`, so it stops where a
        // table ends. The update that needs the next value reports it.
        let defined = self.hazard.run_lengths().unwrap_or(usize::MAX);
        self.extend_hazard(hazard_values.min(defined))?;
        self.likelihood.reserve(run_lengths)?;
        for buffer in [
            &mut self.log_posterior,
            &mut self.posterior,
            &mut self.next_log_posterior,
            &mut self.next_posterior,
            &mut self.terms,
        ] {
            buffer.reserve(run_lengths.saturating_sub(buffer.len()));
        }
        Ok(())
    }

    /// Evaluates the hazard for run lengths up to `run_lengths - 1`.
    fn extend_hazard(&mut self, run_lengths: usize) -> Result<(), Error> {
        for run_length in self.log_hazard.len()..run_lengths {
            if self
                .hazard
                .run_lengths()
                .is_some_and(|defined| run_length >= defined)
            {
                return Err(Error::HazardUndefined { run_length });
            }
            let value = self.hazard.probability(run_length);
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::HazardOutOfRange { run_length, value });
            }
            self.log_hazard.push(T::from_f64(value.ln()));
            self.log_survival.push(T::from_f64((-value).ln_1p()));
        }
        Ok(())
    }
}
