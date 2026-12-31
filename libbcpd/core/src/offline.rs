//! The offline recursions of Fearnhead (2006): the evidence of every
//! suffix, the distribution of the `j`-th changepoint, and the marginal
//! probability of a changepoint at each index.
//!
//! Notation, 0-indexed, for a series of `n` observations. `g(l)` is the
//! prior mass of a segment of length `l` and `G` its cumulative sum.
//! `P[a, t]` is the marginal likelihood of `data[a..=t]` as one segment.
//! `Q[t]` is the evidence of `data[t..]` given that a segment starts at `t`
//! (equation 2 of the paper):
//!
//! ```text
//! Q[t] = sum_{s=t}^{n-2} P[t, s] g(s+1-t) Q[s+1]  +  P[t, n-1] (1 - G(n-1-t))
//! ```
//!
//! Every quantity is held as its logarithm, in `f64`.

use crate::error::Error;
use crate::length_prior::LengthPrior;
use crate::logspace::{log_add_exp, log_sum_exp};
use crate::segment::SegmentLikelihood;
use crate::transition::{ProductSettings, TransitionRows};

const NEG_INF: f64 = f64::NEG_INFINITY;

/// The changepoint table stops at the first row whose total log mass is
/// below this. The exponential of every later entry is 0 in `f64`.
const NEGLIGIBLE_LOG_MASS: f64 = -1000.0;

/// A term this far below a running sum, in logarithm, is left out of it by
/// [`offline_changepoint_marginals`]. `n` such terms change the logarithm
/// of the sum by at most `n exp(-50)`, which is `2e-22 n`.
const BELOW_ROUNDING: f64 = -50.0;

/// The tables of [`offline_changepoint_detection`], as the Python function
/// of the same name returns them.
#[derive(Debug, Clone, PartialEq)]
pub struct OfflineTables {
    observations: usize,
    log_evidence: Vec<f64>,
    log_segment: Vec<f64>,
    log_changepoint: Vec<f64>,
}

impl OfflineTables {
    /// The number of observations `n`.
    pub fn observations(&self) -> usize {
        self.observations
    }

    /// `Q`: entry `t` is the log evidence of `data[t..]`. `n` entries.
    pub fn log_evidence(&self) -> &[f64] {
        &self.log_evidence
    }

    /// `P` in row-major order, `n` by `n`: entry `a * n + t` is the log
    /// marginal likelihood of `data[a..=t]`, and `-inf` where `t < a`.
    pub fn log_segment(&self) -> &[f64] {
        &self.log_segment
    }

    /// `Pcp` in row-major order, `n - 1` by `n - 1`: entry `j * (n - 1) + t`
    /// is the log probability that the `j`-th changepoint, counted from 0,
    /// falls between `data[t]` and `data[t + 1]`.
    ///
    /// Row `j` sums to the probability of more than `j` changepoints. The
    /// rows after the first one whose sum is below `exp(-1000)` are `-inf`.
    pub fn log_changepoint(&self) -> &[f64] {
        &self.log_changepoint
    }

    /// The log of the column sums of `Pcp`: entry `t` is the log posterior
    /// probability of a changepoint between `data[t]` and `data[t + 1]`.
    /// [`offline_changepoint_marginals`] computes the same without the
    /// tables.
    pub fn log_marginals(&self) -> Vec<f64> {
        let side = self.observations - 1;
        (0..side)
            .map(|t| {
                let column: Vec<f64> = (0..side)
                    .map(|j| self.log_changepoint[j * side + t])
                    .collect();
                log_sum_exp(&column)
            })
            .collect()
    }
}

/// The posterior over changepoint locations of a whole series: `Q`, `P` and
/// `Pcp` of the Python `offline_changepoint_detection`.
///
/// The sum over segment ends is exact. `Pcp[0, t] = P[0, t] g(t+1) Q[t+1] /
/// Q[0]`, and row `j` is row `j - 1` times the transition matrix of the
/// changepoints (section 2.1 of the paper), by [`ProductSettings::default`].
///
/// Time is `O(n^2)` for `Q` and `P` and `O(J n^2)` for `Pcp`, with `J` the
/// number of rows computed. Memory is `20 n^2` bytes.
///
/// # Errors
///
/// - [`Error::LengthPriorTooShort`] if `prior` covers fewer than `n - 1`
///   lengths, and [`Error::LengthPriorMass`] if its mass on the lengths
///   `1..n` exceeds 1.
/// - [`Error::EmptyData`] if the series has no observation.
/// - [`Error::OutOfMemory`] if the transition matrix does not fit.
pub fn offline_changepoint_detection<L: SegmentLikelihood>(
    likelihood: &L,
    prior: &LengthPrior,
) -> Result<OfflineTables, Error> {
    let n = likelihood.observations();
    let side = n.saturating_sub(1);
    let mut tables = OfflineTables {
        observations: n,
        log_evidence: vec![0.0; n],
        log_segment: vec![0.0; n * n],
        log_changepoint: vec![0.0; side * side],
    };
    offline_changepoint_detection_into(
        likelihood,
        prior,
        &ProductSettings::default(),
        &mut tables.log_evidence,
        &mut tables.log_segment,
        &mut tables.log_changepoint,
        &mut || false,
    )?;
    Ok(tables)
}

/// [`offline_changepoint_detection`] into buffers of the caller: `q` of
/// `n` values, `p` of `n * n` and `pcp` of `(n - 1) * (n - 1)`, in the
/// layout of [`OfflineTables`]. Every entry is overwritten.
///
/// `interrupt` is called once per row of each pass. The computation stops
/// with [`Error::Interrupted`] when it returns `true`.
///
/// # Errors
///
/// Those of [`offline_changepoint_detection`], [`Error::BufferLength`],
/// and [`Error::InvalidProductSettings`].
pub fn offline_changepoint_detection_into<L: SegmentLikelihood>(
    likelihood: &L,
    prior: &LengthPrior,
    products: &ProductSettings,
    q: &mut [f64],
    p: &mut [f64],
    pcp: &mut [f64],
    interrupt: &mut dyn FnMut() -> bool,
) -> Result<(), Error> {
    let n = likelihood.observations();
    if n == 0 {
        return Err(Error::EmptyData);
    }
    let side = n - 1;
    for (name, buffer, expected) in [
        ("q", &*q, n),
        ("p", &*p, n * n),
        ("pcp", &*pcp, side * side),
    ] {
        if buffer.len() != expected {
            return Err(Error::BufferLength {
                name,
                expected,
                got: buffer.len(),
            });
        }
    }
    products.validate()?;
    let (log_mass, log_survival) = prior.tables(n)?;

    // Backward pass. Row t of P holds the segments that start at t.
    let mut terms = vec![0.0; n];
    for t in (0..n).rev() {
        if interrupt() {
            return Err(Error::Interrupted);
        }
        let (impossible, row) = p[t * n..(t + 1) * n].split_at_mut(t);
        impossible.fill(NEG_INF);
        likelihood.log_marginals(t, row);
        q[t] = log_evidence(row, &q[t + 1..], log_mass, &log_survival, &mut terms);
    }

    // The first changepoint is at t when the first segment is data[0..=t].
    pcp.fill(NEG_INF);
    if q[0] > NEG_INF {
        for t in 0..side {
            pcp[t] = p[t] + q[t + 1] + log_mass[t] - q[0];
        }
    }
    if n < 3 {
        return Ok(());
    }
    let mut rows = TransitionRows::new(p, q, log_mass, products)?;
    for j in 1..side {
        if interrupt() {
            return Err(Error::Interrupted);
        }
        let (done, rest) = pcp.split_at_mut(j * side);
        let previous = &done[(j - 1) * side..];
        // Row j - 1 holds P(more than j - 1 changepoints). Below
        // exp(-1000), every later entry is 0 in f64.
        if log_sum_exp(previous) < NEGLIGIBLE_LOG_MASS {
            break;
        }
        rows.row(j, previous, &mut rest[..side], p, q, log_mass);
    }
    Ok(())
}

/// `Q[t]` from the row of `P` that starts at `t` and from `Q[t + 1..]`.
fn log_evidence(
    row: &[f64],
    later: &[f64],
    log_mass: &[f64],
    log_survival: &[f64],
    terms: &mut [f64],
) -> f64 {
    let count = later.len();
    for (((term, segment), rest), mass) in terms.iter_mut().zip(row).zip(later).zip(log_mass) {
        *term = segment + rest + mass;
    }
    // The last segment data[t..] has length n - t. Its prior probability
    // is P(length >= n - t) = 1 - G(n - 1 - t).
    log_add_exp(
        log_sum_exp(&terms[..count]),
        row[count] + log_survival[count],
    )
}

/// The log posterior probability of a changepoint at each index: the
/// Python `offline_changepoint_marginals`.
///
/// Entry `t`, for `t = 0..n - 1`, is the log probability that a segment
/// ends at `data[t]`. With `F[t] = p(data[0..=t], a segment ends at t)`,
///
/// ```text
/// F[t] = P[0, t] g(t+1)  +  sum_{s=0}^{t-1} F[s] P[s+1, t] g(t-s)
/// P(a segment ends at t | data) = F[t] Q[t+1] / Q[0]
/// ```
///
/// which is the sum over `j` of the rows of `Pcp`. One backward pass gives
/// `Q` and one forward pass gives `F`. Time is `O(n^2)` whatever the number
/// of changepoints, and memory is `O(n)`: the likelihood of every segment
/// is evaluated twice and never stored.
///
/// A term of the forward sum that is `exp(-50)` times the sum so far is
/// left out. The result changes by less than its rounding.
///
/// # Errors
///
/// [`Error::EmptyData`], and the prior errors of
/// [`offline_changepoint_detection`].
pub fn offline_changepoint_marginals<L: SegmentLikelihood>(
    likelihood: &L,
    prior: &LengthPrior,
) -> Result<Vec<f64>, Error> {
    offline_changepoint_marginals_with(likelihood, prior, &mut || false)
}

/// [`offline_changepoint_marginals`] with a callback, called once per row
/// of each pass. The computation stops with [`Error::Interrupted`] when
/// `interrupt` returns `true`.
pub fn offline_changepoint_marginals_with<L: SegmentLikelihood>(
    likelihood: &L,
    prior: &LengthPrior,
    interrupt: &mut dyn FnMut() -> bool,
) -> Result<Vec<f64>, Error> {
    let n = likelihood.observations();
    if n == 0 {
        return Err(Error::EmptyData);
    }
    let (log_mass, log_survival) = prior.tables(n)?;
    let mut row = vec![0.0; n];
    let mut terms = vec![0.0; n];
    let mut q = vec![0.0; n];
    for t in (0..n).rev() {
        if interrupt() {
            return Err(Error::Interrupted);
        }
        let row = &mut row[..n - t];
        likelihood.log_marginals(t, row);
        q[t] = log_evidence(row, &q[t + 1..], log_mass, &log_survival, &mut terms);
    }

    // Start a adds F[a - 1] P[a, t] g(t - a + 1) to every t >= a, and
    // F[-1] = 1. F[a - 1] has received every start below a by then.
    let mut forward = vec![NEG_INF; n - 1];
    for a in 0..n - 1 {
        if interrupt() {
            return Err(Error::Interrupted);
        }
        let before = if a == 0 { 0.0 } else { forward[a - 1] };
        if before == NEG_INF {
            continue;
        }
        let row = &mut row[..n - a];
        likelihood.log_marginals(a, row);
        for ((sum, segment), mass) in forward[a..].iter_mut().zip(&*row).zip(log_mass) {
            let term = before + segment + mass;
            if term - *sum > BELOW_ROUNDING {
                *sum = log_add_exp(*sum, term);
            }
        }
    }
    if q[0] == NEG_INF {
        forward.fill(NEG_INF);
    } else {
        for (sum, rest) in forward.iter_mut().zip(&q[1..]) {
            *sum = *sum + rest - q[0];
        }
    }
    Ok(forward)
}
