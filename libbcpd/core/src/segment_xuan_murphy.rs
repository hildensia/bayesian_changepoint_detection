//! The two segment likelihoods of Xuan and Murphy (2007) whose prior scale
//! comes from the segment itself: independent features and full covariance.

use crate::error::Error;
use crate::segment::SegmentLikelihood;

/// `ln(pi)`.
const LN_PI: f64 = 1.144_729_885_849_400_2;

/// The smallest prior variance `v0`: `_V0_FLOOR` of the Python module. A
/// constant segment has variance 0, whose logarithm is `-inf`.
const VARIANCE_FLOOR: f64 = 1e-8;

/// The number of observations of `data`, which holds `dims` values each.
///
/// # Errors
///
/// [`Error::ZeroDimensions`], [`Error::BufferLength`] if `data` is not a
/// whole number of observations, [`Error::EmptyData`],
/// [`Error::NonFiniteObservation`], whose index counts observations, and
/// [`Error::SquaresOverflow`].
fn observations(data: &[f64], dims: usize) -> Result<usize, Error> {
    if dims == 0 {
        return Err(Error::ZeroDimensions);
    }
    if data.len() % dims != 0 {
        return Err(Error::BufferLength {
            name: "data",
            expected: data.len().next_multiple_of(dims),
            got: data.len(),
        });
    }
    if data.is_empty() {
        return Err(Error::EmptyData);
    }
    if let Some(position) = data.iter().position(|x| !x.is_finite()) {
        return Err(Error::NonFiniteObservation {
            index: position / dims,
        });
    }
    // Every sum of a segment is bounded by this one.
    if !data.iter().map(|x| x * x).sum::<f64>().is_finite() {
        return Err(Error::SquaresOverflow);
    }
    Ok(data.len() / dims)
}

/// `value`, or `-inf` for a NaN. A NaN needs sums at the end of the range of
/// `f64`: the constructors bound the sum of the squares of the series, and
/// its rounding can still reach `inf`.
fn or_impossible(value: f64) -> f64 {
    if value >= f64::NEG_INFINITY {
        value
    } else {
        f64::NEG_INFINITY
    }
}

/// The sums of the segments with one start, in the order of their lengths.
///
/// Observations are relative to the first one of the row, so data near
/// `1e10` keep the precision of data near 0, and the scatter around the mean
/// grows by one non-negative term per observation (Welford's update). The
/// Python classes take both from prefix sums of the data minus the mean of
/// the series.
struct Row<'a> {
    first: &'a [f64],
    /// The number of observations so far.
    length: f64,
    /// Per dimension, the sum of the observations minus `first`.
    sum: Vec<f64>,
    /// Per dimension, the last observation minus the mean of the ones
    /// before it, times `sqrt((length - 1) / length)`. The scatter matrix
    /// around the mean grows by the outer product of this vector with
    /// itself.
    step: Vec<f64>,
    /// Per dimension, the scatter around the mean: the sum of the squares
    /// of `step` so far.
    scatter: Vec<f64>,
}

impl<'a> Row<'a> {
    fn new(first: &'a [f64]) -> Self {
        Self {
            first,
            length: 0.0,
            sum: vec![0.0; first.len()],
            step: vec![0.0; first.len()],
            scatter: vec![0.0; first.len()],
        }
    }

    fn push(&mut self, x: &[f64]) {
        let before = self.length;
        self.length += 1.0;
        if before == 0.0 {
            // `x` is `first`, and the sums are 0.
            return;
        }
        let weight = (before / self.length).sqrt();
        for (k, value) in x.iter().enumerate() {
            let y = value - self.first[k];
            self.step[k] = weight * (y - self.sum[k] / before);
            self.scatter[k] += self.step[k] * self.step[k];
            self.sum[k] += y;
        }
    }

    /// The mean of dimension `k`.
    fn mean(&self, k: usize) -> f64 {
        self.first[k] + self.sum[k] / self.length
    }

    /// `v0`, the variance of all the values of the segment as one sample,
    /// with the floor of the Python classes.
    ///
    /// It is the scatter within the dimensions plus the spread of their
    /// means. The means are taken relative to the first value of the row, so
    /// that dimensions near one large value keep their differences.
    fn prior_variance(&self) -> f64 {
        let dims = self.first.len();
        let relative = |k: usize| (self.first[k] - self.first[0]) + self.sum[k] / self.length;
        let center = (0..dims).map(relative).sum::<f64>() / dims as f64;
        let spread: f64 = (0..dims)
            .map(|k| (relative(k) - center) * (relative(k) - center))
            .sum();
        let within: f64 = self.scatter.iter().sum();
        let variance = (within + self.length * spread) / (self.length * dims as f64);
        variance.max(VARIANCE_FLOOR)
    }
}

/// Zero-mean Normal features, independent, each with an unknown variance:
/// the counterpart of `offline_likelihoods.IndependentFeaturesLikelihood`
/// in the Python package.
///
/// This is the independent model of Xuan and Murphy (2007), "Modeling
/// changing dependency structure in multivariate time series", section 3.1,
/// with the prior of the Python class. A segment of `m` observations of `D`
/// features has `N0 = D` prior observations and the prior scale `v0`, the
/// variance of all its `m D` values as one sample, at least `1e-8`. With
/// `V_k = v0 + sum_i x_ik^2` for feature `k`:
///
/// ```text
/// ln p = D (-(m / 2) ln(pi) + (N0 / 2) ln(v0)
///           - lgamma(N0 / 2) + lgamma((N0 + m) / 2))
///        - ((N0 + m) / 2) sum_k ln(V_k)
/// ```
///
/// For a fixed `v0` this is the marginal likelihood of
/// `x_ik ~ Normal(0, variance_k)` with
/// `variance_k ~ InverseGamma(N0 / 2, v0 / 2)`. The prior depends on the
/// segment through `v0`, as in the Python class.
///
/// The terms that depend on `m` only are in a table by length. The sum of
/// squares of a feature is the scatter around its mean plus `m` times the
/// square of the mean, two non-negative terms. A row takes both relative to
/// its first observation.
#[derive(Debug, Clone)]
pub struct SegmentIndependentFeatures {
    dims: usize,
    /// `dims` values per observation.
    data: Vec<f64>,
    /// `by_length[m]` is the part of `ln p` that depends on `m` only.
    by_length: Vec<f64>,
}

impl SegmentIndependentFeatures {
    /// The model of `data`, which holds one observation after the other,
    /// `dims` values each.
    ///
    /// # Errors
    ///
    /// - [`Error::ZeroDimensions`] if `dims` is 0, and
    ///   [`Error::BufferLength`] if `data` is not a whole number of
    ///   observations.
    /// - [`Error::EmptyData`] and [`Error::NonFiniteObservation`], whose
    ///   index counts observations.
    /// - [`Error::SquaresOverflow`] if the sum of the squares of the values
    ///   is not finite. The Python class returns `-inf` or NaN then.
    pub fn new(data: &[f64], dims: usize) -> Result<Self, Error> {
        let n = observations(data, dims)?;
        let d = dims as f64;
        let prior = libm::lgamma(0.5 * d);
        let by_length = (0..=n)
            .map(|m| {
                let m = m as f64;
                d * (libm::lgamma(0.5 * (d + m)) - prior - 0.5 * m * LN_PI)
            })
            .collect();
        Ok(Self {
            dims,
            data: data.to_vec(),
            by_length,
        })
    }

    /// The number of values of one observation.
    pub fn dims(&self) -> usize {
        self.dims
    }
}

impl SegmentLikelihood for SegmentIndependentFeatures {
    fn observations(&self) -> usize {
        self.data.len() / self.dims
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.observations() - start);
        let dims = self.dims;
        let d = dims as f64;
        let rows = self.data[start * dims..].chunks_exact(dims);
        let mut row = Row::new(&self.data[start * dims..][..dims]);
        let constants = &self.by_length[1..];
        for ((slot, x), constant) in out.iter_mut().zip(rows).zip(constants) {
            row.push(x);
            let m = row.length;
            let v0 = row.prior_variance();
            let mut log_posterior = 0.0;
            for (k, scatter) in row.scatter.iter().enumerate() {
                let mean = row.mean(k);
                log_posterior += (v0 + scatter + m * (mean * mean)).ln();
            }
            *slot = or_impossible(constant + 0.5 * d * d * v0.ln() - 0.5 * (d + m) * log_posterior);
        }
    }
}

/// The values that a row of [`SegmentFullCovariance`] works on: two
/// triangles of a matrix of side `dims` and one vector.
fn work_space(dims: usize) -> usize {
    dims.saturating_mul(dims.saturating_add(2))
}

/// Zero-mean Normal vectors with an unknown covariance matrix: the
/// counterpart of `offline_likelihoods.FullCovarianceLikelihood` in the
/// Python package.
///
/// This is the full covariance model of Xuan and Murphy (2007), "Modeling
/// changing dependency structure in multivariate time series", section 3.2,
/// with the prior of the Python class. A segment of `m` observations of `D`
/// components has `N0 = D` prior observations and the prior scale matrix
/// `v0 I`, where `v0` is the variance of all its `m D` values as one sample,
/// at least `1e-8`. With `V = v0 I + sum_i x_i x_i^T`:
///
/// ```text
/// ln p = -(m D / 2) ln(pi) + (N0 / 2) D ln(v0)
///        - lmgamma_D(N0 / 2) + lmgamma_D((N0 + m) / 2)
///        - ((N0 + m) / 2) ln det(V)
/// ```
///
/// For a fixed `v0` this is the marginal likelihood of
/// `x_i ~ Normal(0, covariance)` with
/// `covariance ~ InverseWishart(N0, v0 I)`. The prior depends on the segment
/// through `v0`, as in the Python class.
///
/// The terms that depend on `m` only are in a table by length. `V` is
/// `v0 I + S + m xbar xbar^T`, with the mean `xbar` and the scatter matrix
/// `S` around it. A row adds one term of rank one to `S` per observation
/// (Welford's update), relative to its first observation. The term of the
/// mean goes through the matrix determinant lemma, as
/// `_logdet_plus_rank_one` of the Python class does, so that data far from
/// 0 cannot swamp `v0 I + S`:
///
/// ```text
/// ln det(V) = 2 sum of ln(L_ii) + ln(1 + m |L^-1 xbar|^2)
/// ```
///
/// `L` is the Cholesky factor of `v0 I + S`, computed for every segment in
/// `O(D^3)`, because `v0` changes with the segment. `v0` is at least the
/// trace of `S` over `m D`, so the condition number of `v0 I + S` is at
/// most `m D + 1` and the factor exists. The Python class takes `S` as a
/// difference of prefix sums, which can come out indefinite to rounding,
/// and then projects it onto the positive semi-definite matrices.
#[derive(Debug, Clone)]
pub struct SegmentFullCovariance {
    dims: usize,
    /// `dims` values per observation.
    data: Vec<f64>,
    /// `by_length[m]` is the part of `ln p` that depends on `m` only.
    by_length: Vec<f64>,
}

impl SegmentFullCovariance {
    /// The model of `data`, which holds one observation after the other,
    /// `dims` values each.
    ///
    /// # Errors
    ///
    /// Those of [`SegmentIndependentFeatures::new`], and
    /// [`Error::OutOfMemory`] if the work space of a row, about
    /// `8 dims^2` bytes, cannot be allocated.
    pub fn new(data: &[f64], dims: usize) -> Result<Self, Error> {
        let n = observations(data, dims)?;
        // `log_marginals` cannot report a failed allocation, so one of the
        // same size is tried here.
        let values = work_space(dims);
        Vec::<f64>::new()
            .try_reserve_exact(values)
            .map_err(|_| Error::OutOfMemory {
                bytes: values.saturating_mul(size_of::<f64>()),
            })?;
        let d = dims as f64;
        // The term `D (D - 1) / 4 ln(pi)` of `lmgamma_D` cancels in the
        // difference of the two.
        let log_gammas = |a: f64| -> f64 {
            (0..dims)
                .map(|j| libm::lgamma(a - 0.5 * j as f64))
                .sum::<f64>()
        };
        let prior = log_gammas(0.5 * d);
        let by_length = (0..=n)
            .map(|m| {
                let m = m as f64;
                log_gammas(0.5 * (d + m)) - prior - 0.5 * m * d * LN_PI
            })
            .collect();
        Ok(Self {
            dims,
            data: data.to_vec(),
            by_length,
        })
    }

    /// The number of values of one observation.
    pub fn dims(&self) -> usize {
        self.dims
    }
}

/// Writes to `factor` the Cholesky factor of `scatter + v0 I`, both lower
/// triangles by rows. Returns the sum of the logarithms of its diagonal, or
/// `None` if a pivot is not positive and finite.
fn factorize(scatter: &[f64], v0: f64, factor: &mut [f64], dims: usize) -> Option<f64> {
    let mut log_diagonal = 0.0;
    let mut row = 0;
    for i in 0..dims {
        let mut column = 0;
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| factor[row + k] * factor[column + k]).sum();
            let rest = scatter[row + j] - dot;
            if j < i {
                factor[row + j] = rest / factor[column + j];
            } else {
                let pivot = rest + v0;
                if !(pivot > 0.0 && pivot.is_finite()) {
                    return None;
                }
                factor[row + j] = pivot.sqrt();
                log_diagonal += 0.5 * pivot.ln();
            }
            column += j + 1;
        }
        row += i + 1;
    }
    Some(log_diagonal)
}

impl SegmentLikelihood for SegmentFullCovariance {
    fn observations(&self) -> usize {
        self.data.len() / self.dims
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.observations() - start);
        let dims = self.dims;
        let d = dims as f64;
        let triangle = dims * (dims + 1) / 2;
        let rows = self.data[start * dims..].chunks_exact(dims);
        let mut row = Row::new(&self.data[start * dims..][..dims]);
        // The scatter matrix around the mean, the factor of `v0 I` plus it,
        // and the solution of the triangular system.
        let mut work = vec![0.0; work_space(dims)];
        let (scatter, rest) = work.split_at_mut(triangle);
        let (factor, solved) = rest.split_at_mut(triangle);
        let constants = &self.by_length[1..];
        for ((slot, x), constant) in out.iter_mut().zip(rows).zip(constants) {
            row.push(x);
            let m = row.length;
            let mut entry = 0;
            for i in 0..dims {
                for j in 0..=i {
                    scatter[entry] += row.step[i] * row.step[j];
                    entry += 1;
                }
            }
            let v0 = row.prior_variance();
            let Some(log_diagonal) = factorize(scatter, v0, factor, dims) else {
                // Only where a sum left the range of `f64`.
                *slot = f64::NEG_INFINITY;
                continue;
            };
            // Forward substitution: `solved = L^-1 xbar`.
            let mut squared = 0.0;
            let mut position = 0;
            for i in 0..dims {
                let mut rest = row.mean(i);
                for (entry, value) in factor[position..position + i].iter().zip(&*solved) {
                    rest -= entry * value;
                }
                let value = rest / factor[position + i];
                solved[i] = value;
                squared += value * value;
                position += i + 1;
            }
            let log_det = 2.0 * log_diagonal + (m * squared).ln_1p();
            *slot = or_impossible(constant + 0.5 * d * d * v0.ln() - 0.5 * (d + m) * log_det);
        }
    }
}
