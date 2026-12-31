//! Multivariate Student-t predictive from a Normal-Wishart prior.

use crate::error::Error;
use crate::likelihood::{Likelihood, Rejection};
use crate::real::Real;

/// Up to this many dimensions, scoring an observation keeps its work space
/// on the stack. Above it, each call allocates once.
const STACK_DIMS: usize = 16;

/// Constants of one run length. They depend on the prior and on the run
/// length only, never on the data, so each is computed once.
#[derive(Debug, Clone, Copy)]
struct RunConstants<T> {
    /// `(nu_r + 1) / 2`: the exponent of the density.
    exponent: T,
    /// `kappa_r / (kappa_r + 1)`: scales the outer product of a residual
    /// into the increment of the inverse scale matrix.
    weight: T,
    /// The square root of `weight`.
    sqrt_weight: T,
    /// `1 / (kappa_r + 1)`: the step of the mean toward a new observation.
    gain: T,
    /// `lgamma((nu_r + 1) / 2) - lgamma((nu_r - D + 1) / 2)
    /// - (D / 2) ln(pi (kappa_r + 1) / kappa_r)`.
    log_norm: T,
}

/// Normal-Wishart model with a multivariate Student-t predictive, one
/// posterior per run length. The counterpart of
/// `online_likelihoods.MultivariateT` in the Python package.
///
/// The data are Gaussian vectors of `D` components with unknown mean and
/// precision matrix. The prior is `precision ~ Wishart(nu, W)` and
/// `mean | precision ~ Normal(mu, (kappa * precision)^-1)`. The model keeps
/// `T = W^-1`, the inverse scale matrix. After one more observation `x` the
/// parameters follow Murphy (2007), "Conjugate Bayesian analysis of the
/// Gaussian distribution", equations 252 to 255, for a batch of one:
///
/// ```text
/// kappa' = kappa + 1      mu' = mu + (x - mu) / (kappa + 1)
/// nu'    = nu + 1         T'  = T + kappa / (kappa + 1) (x - mu)(x - mu)^T
/// ```
///
/// The predictive (Murphy, equation 258) is a multivariate Student-t with
/// `nu - D + 1` degrees of freedom, location `mu` and shape matrix
/// `T (kappa + 1) / (kappa (nu - D + 1))`. With `T = L L^T`, `L` lower
/// triangular, and `q = |L^-1 (x - mu)|^2`, its logarithm is
///
/// ```text
/// lgamma((nu + 1) / 2) - lgamma((nu - D + 1) / 2)
///     - (D / 2) ln(pi (kappa + 1) / kappa)
///     - sum of ln(L_ii) - ((nu + 1) / 2) ln(1 + kappa q / (kappa + 1))
/// ```
///
/// `kappa` and `nu` depend on the run length only, so the first two lines
/// are a constant per run length, computed once in `f64`.
///
/// The state of a run is its mean and `L`, not `T`. The update of `T` adds
/// a positive semi-definite matrix of rank one, and
/// [`update_factor`](fn@update_factor) turns `L` into the factor of the sum
/// with sums of squares only. So `L` keeps a positive diagonal in floating
/// point, and no run needs a second factorization or a jitter. The Python
/// class keeps `T` in float32 and factors it at every step.
///
/// Means are kept relative to the first observation, as in
/// [`StudentT`](crate::StudentT): the subtraction is done in `f64` before
/// rounding to `T`, so data near `1e10` keep the precision of data near 0.
#[derive(Debug, Clone)]
pub struct MultivariateT<T: Real> {
    dims: usize,
    dof: f64,
    kappa: f64,
    mu: Vec<f64>,
    /// The first observation, once there is one. Until then it is `mu`, so
    /// that the prior mean relative to it is 0.
    shift: Vec<f64>,
    shifted: bool,
    /// Indexed by run length. At least as long as the number of records.
    constants: Vec<RunConstants<T>>,
    /// One record of `stride()` values per run length: the mean relative to
    /// the shift (`dims` values), the lower triangle of `L` by rows
    /// (`dims (dims + 1) / 2` values), and the sum of `ln(L_ii)`. Record 0
    /// is the prior.
    statistics: Vec<T>,
    /// Work space of `absorb`: the centered observation, then the vector of
    /// the rank-one update. `2 dims` values.
    work: Vec<T>,
}

impl<T: Real> MultivariateT<T> {
    /// A model of `mu.len()` dimensions with `dof` degrees of freedom,
    /// mean precision `kappa`, prior mean `mu` and inverse scale matrix
    /// `scale_inv`, in row-major order.
    ///
    /// `scale_inv` is `T = W^-1`, the inverse of the argument `scale` of the
    /// Python class, which is its attribute `scale_inv0`. Only its lower
    /// triangle is read.
    ///
    /// # Errors
    ///
    /// - [`Error::BufferLength`] if `mu` is empty or `scale_inv` does not
    ///   hold `mu.len()^2` values.
    /// - [`Error::InvalidPrior`] unless `dof > mu.len() - 1` and `kappa > 0`,
    ///   both finite, and `mu` is finite.
    /// - [`Error::NotPositiveDefinite`] if `scale_inv` has no Cholesky
    ///   factor, or if the factor has no positive, finite diagonal after
    ///   rounding to `T`.
    ///
    /// The Python class checks none of these. Torch raises at the first
    /// observation, or adds a jitter to the matrix and runs.
    pub fn new(dof: f64, kappa: f64, mu: &[f64], scale_inv: &[f64]) -> Result<Self, Error> {
        let dims = mu.len();
        if dims == 0 {
            return Err(Error::BufferLength {
                name: "mu",
                expected: 1,
                got: 0,
            });
        }
        if scale_inv.len() != dims * dims {
            return Err(Error::BufferLength {
                name: "scale_inv",
                expected: dims * dims,
                got: scale_inv.len(),
            });
        }
        if !(dof > (dims - 1) as f64 && dof.is_finite()) {
            return Err(Error::InvalidPrior {
                name: "dof",
                value: dof,
            });
        }
        if !(kappa > 0.0 && kappa.is_finite()) {
            return Err(Error::InvalidPrior {
                name: "kappa",
                value: kappa,
            });
        }
        if let Some(&value) = mu.iter().find(|value| !value.is_finite()) {
            return Err(Error::InvalidPrior { name: "mu", value });
        }
        let factor =
            cholesky(scale_inv, dims).ok_or(Error::NotPositiveDefinite { name: "scale_inv" })?;
        let mut statistics = vec![T::ZERO; dims];
        let mut log_diagonal = 0.0;
        for row in 0..dims {
            for column in 0..=row {
                let value = factor[row * dims + column];
                let rounded = T::from_f64(value);
                let positive = row != column || rounded > T::ZERO;
                if !(rounded.is_finite() && positive) {
                    return Err(Error::NotPositiveDefinite { name: "scale_inv" });
                }
                statistics.push(rounded);
            }
            log_diagonal += factor[row * dims + row].ln();
        }
        statistics.push(T::from_f64(log_diagonal));
        let mut model = Self {
            dims,
            dof,
            kappa,
            mu: mu.to_vec(),
            shift: mu.to_vec(),
            shifted: false,
            constants: Vec::new(),
            statistics,
            work: vec![T::ZERO; 2 * dims],
        };
        model.extend_constants(1);
        Ok(model)
    }

    /// The number of components of an observation.
    pub fn dims(&self) -> usize {
        self.dims
    }

    /// The posterior mean after a run of `run_length` observations, in the
    /// units of the data. `None` for a run length that is not tracked.
    pub fn posterior_mean(&self, run_length: usize) -> Option<Vec<f64>> {
        if run_length == 0 {
            return Some(self.mu.clone());
        }
        let record = self
            .statistics
            .chunks_exact(self.stride())
            .nth(run_length)?;
        Some(
            record[..self.dims]
                .iter()
                .zip(&self.shift)
                .map(|(mean, shift)| mean.to_f64() + shift)
                .collect(),
        )
    }

    /// The number of values in the lower triangle of `L`.
    fn triangle(&self) -> usize {
        self.dims * (self.dims + 1) / 2
    }

    /// The number of values in the record of one run length.
    fn stride(&self) -> usize {
        self.dims + self.triangle() + 1
    }

    fn extend_constants(&mut self, run_lengths: usize) {
        let dims = self.dims as f64;
        for r in self.constants.len()..run_lengths {
            let kappa = self.kappa + r as f64;
            let dof = self.dof + r as f64;
            let log_norm = libm::lgamma(0.5 * (dof + 1.0))
                - libm::lgamma(0.5 * (dof - dims + 1.0))
                - 0.5 * dims * (std::f64::consts::PI * (kappa + 1.0) / kappa).ln();
            let weight = kappa / (kappa + 1.0);
            self.constants.push(RunConstants {
                exponent: T::from_f64(0.5 * (dof + 1.0)),
                weight: T::from_f64(weight),
                sqrt_weight: T::from_f64(weight.sqrt()),
                gain: T::from_f64(1.0 / (kappa + 1.0)),
                log_norm: T::from_f64(log_norm),
            });
        }
    }
}

/// Writes `x - shift` to `centered`, with the subtraction in `f64`.
fn center<T: Real>(x: &[f64], shift: &[f64], centered: &mut [T]) {
    for ((slot, value), shift) in centered.iter_mut().zip(x).zip(shift) {
        *slot = T::from_f64(value - shift);
    }
}

/// The lower Cholesky factor of the symmetric matrix whose lower triangle
/// is in `matrix`, `dims` by `dims` in row-major order. `None` if a pivot is
/// not positive and finite. The upper triangle of the result is 0.
pub(crate) fn cholesky(matrix: &[f64], dims: usize) -> Option<Vec<f64>> {
    let mut factor = vec![0.0; dims * dims];
    for row in 0..dims {
        for column in 0..=row {
            let dot: f64 = (0..column)
                .map(|k| factor[row * dims + k] * factor[column * dims + k])
                .sum();
            let rest = matrix[row * dims + column] - dot;
            factor[row * dims + column] = if row == column {
                if !(rest > 0.0 && rest.is_finite()) {
                    return None;
                }
                rest.sqrt()
            } else {
                rest / factor[column * dims + column]
            };
        }
    }
    Some(factor)
}

/// Writes to `target` the Cholesky factor of `L L^T + v v^T`, where `source`
/// holds `L` and `vector` holds `v`. Both factors are lower triangles by
/// rows. Returns the sum of the logarithms of the new diagonal. `vector` is
/// overwritten.
///
/// This is the rank-one update of Gill, Golub, Murray and Saunders (1974),
/// "Methods for modifying matrix factorizations", Mathematics of Computation
/// 28(126), section 3, as LINPACK's `dchud` does it. A plane rotation of
/// column `k` and `v` makes `v_k` zero. The new diagonal entry is
/// `sqrt(L_kk^2 + v_k^2)`, which is at least `L_kk`, and a rotation loses
/// no digits however large `v` is. Where the squares overflow or underflow
/// `T`, the root is taken with scaling, as `drotg` does.
pub(crate) fn update_factor<T: Real>(source: &[T], target: &mut [T], vector: &mut [T]) -> T {
    // The product of the diagonal, with its logarithm taken before the
    // product can leave the range of `f64`.
    let mut product = 1.0_f64;
    let mut log_diagonal = 0.0_f64;
    // The position of `L_kk`.
    let mut diagonal = 0;
    for k in 0..vector.len() {
        let pivot = source[diagonal];
        let (head, rest) = vector[k..].split_first_mut().expect("k < dims");
        let squares = pivot * pivot + *head * *head;
        // The squares leave the range of `T` before their root does.
        let updated = if squares >= T::MIN_POSITIVE && squares.is_finite() {
            squares.sqrt()
        } else {
            pivot.hypot(*head)
        };
        let cosine = pivot / updated;
        let sine = *head / updated;
        target[diagonal] = updated;
        // Down column `k`: row `i` holds it `i + 1` values after row `i - 1`.
        let mut below = diagonal + k + 1;
        for (i, value) in (k + 1..).zip(rest) {
            let entry = source[below];
            target[below] = cosine * entry + sine * *value;
            *value = cosine * *value - sine * entry;
            below += i + 1;
        }
        product *= updated.to_f64();
        if !(1e-100..=1e100).contains(&product) {
            log_diagonal += product.ln();
            product = 1.0;
        }
        diagonal += k + 2;
    }
    T::from_f64(log_diagonal + product.ln())
}

impl<T: Real> Likelihood<T> for MultivariateT<T> {
    type Observation = [f64];

    fn check(&self, x: &[f64]) -> Result<(), Rejection> {
        if x.len() != self.dims {
            return Err(Rejection::Dimension {
                expected: self.dims,
                got: x.len(),
            });
        }
        if x.iter().all(|value| value.is_finite()) {
            Ok(())
        } else {
            Err(Rejection::NonFinite)
        }
    }

    fn reserve(&mut self, run_lengths: usize) -> Result<(), Error> {
        let values = run_lengths.saturating_mul(self.stride());
        self.statistics
            .try_reserve(values.saturating_sub(self.statistics.len()))
            .map_err(|_| Error::OutOfMemory {
                bytes: values.saturating_mul(size_of::<T>()),
            })?;
        self.extend_constants(run_lengths);
        Ok(())
    }

    fn run_lengths(&self) -> usize {
        self.statistics.len() / self.stride()
    }

    fn log_predictive(&self, x: &[f64], out: &mut [T]) {
        debug_assert_eq!(out.len(), self.run_lengths());
        let dims = self.dims;
        let mut stack = [T::ZERO; 2 * STACK_DIMS];
        let mut heap = Vec::new();
        let work = if dims <= STACK_DIMS {
            &mut stack[..2 * dims]
        } else {
            heap.resize(2 * dims, T::ZERO);
            &mut heap[..]
        };
        let (centered, solved) = work.split_at_mut(dims);
        center(x, &self.shift, centered);

        let triangle = self.triangle();
        let records = self.statistics.chunks_exact(self.stride());
        for ((slot, record), constants) in out.iter_mut().zip(records).zip(&self.constants) {
            let (mean, rest) = record.split_at(dims);
            let (factor, log_diagonal) = rest.split_at(triangle);
            // Forward substitution: `solved = L^-1 (x - mean)`.
            let mut squared = T::ZERO;
            let mut row = 0;
            for i in 0..dims {
                let mut rest = centered[i] - mean[i];
                for j in 0..i {
                    rest = rest - factor[row + j] * solved[j];
                }
                let value = rest / factor[row + i];
                solved[i] = value;
                squared = squared + value * value;
                row += i + 1;
            }
            let value = constants.log_norm
                - log_diagonal[0]
                - constants.exponent * (constants.weight * squared).ln_1p();
            // NaN only where the statistics of the run overflowed `T`. The
            // residual that did it is beyond the range of `T` too, so the
            // run has no mass left.
            *slot = if value >= T::NEG_INFINITY {
                value
            } else {
                T::NEG_INFINITY
            };
        }
    }

    fn absorb(&mut self, x: &[f64], limit: usize) {
        let dims = self.dims;
        let stride = self.stride();
        if !self.shifted {
            self.shift.copy_from_slice(x);
            self.shifted = true;
        }
        for ((slot, mu), shift) in self.statistics.iter_mut().zip(&self.mu).zip(&self.shift) {
            *slot = T::from_f64(mu - shift);
        }
        let kept = (self.run_lengths() + 1).min(limit);
        self.extend_constants(kept);
        self.statistics.resize(kept * stride, T::ZERO);

        let (centered, vector) = self.work.split_at_mut(dims);
        center(x, &self.shift, centered);
        // Downward, so that each run is read before it is overwritten.
        for r in (0..kept - 1).rev() {
            let constants = self.constants[r];
            let (read, written) = self.statistics.split_at_mut((r + 1) * stride);
            let source = &read[r * stride..];
            let target = &mut written[..stride];
            for k in 0..dims {
                let residual = centered[k] - source[k];
                target[k] = source[k] + residual * constants.gain;
                vector[k] = residual * constants.sqrt_weight;
            }
            target[stride - 1] = update_factor(
                &source[dims..stride - 1],
                &mut target[dims..stride - 1],
                vector,
            );
        }
    }
}
