//! Marginal likelihood of whole segments of Gaussian vectors under a
//! Normal-Wishart prior.

use crate::error::Error;
use crate::multivariate_t::{cholesky, update_factor};
use crate::segment::SegmentLikelihood;

/// `ln(pi)`.
const LN_PI: f64 = 1.144_729_885_849_400_2;

/// Gaussian vectors with unknown mean and precision matrix under a
/// Normal-Wishart prior: the counterpart of `offline_likelihoods.MultivariateT`
/// in the Python package.
///
/// The prior is `precision ~ Wishart(dof, Psi^-1)` and
/// `mean | precision ~ Normal(mu, (kappa * precision)^-1)`. A segment of `m`
/// observations of `D` components, with mean `xbar` and scatter matrix `S`
/// around it, has the marginal likelihood of Murphy (2007), "Conjugate
/// Bayesian analysis of the Gaussian distribution", equation 266, with the
/// posterior of equations 251 to 254. Xuan and Murphy (2007), "Modeling
/// changing dependency structure in multivariate time series", use it as the
/// segment likelihood.
///
/// ```text
/// kappa_m = kappa + m          dof_m = dof + m
/// Psi_m   = Psi + S + (kappa m / kappa_m) (xbar - mu)(xbar - mu)^T
///
/// ln p = lmgamma_D(dof_m / 2) - lmgamma_D(dof / 2)
///        + (dof / 2) ln det(Psi) - (dof_m / 2) ln det(Psi_m)
///        + (D / 2) (ln(kappa) - ln(kappa_m)) - (m D / 2) ln(pi)
/// ```
///
/// Every term but `ln det(Psi_m)` depends on `m` only, so the model keeps
/// their sum in a table by length.
///
/// The model keeps no prefix sums. A row holds the segments with one start
/// in the order of their lengths, and one more observation `x` adds a term
/// of rank one to the scatter around the mean (Welford's update):
///
/// ```text
/// S_{m+1} = S_m + (m / (m + 1)) (x - xbar_m)(x - xbar_m)^T
/// ```
///
/// So the row keeps `L`, the Cholesky factor of `Psi + S_m`, and
/// `update_factor` of the online model turns it into the factor of the next
/// length in `O(D^2)`. The term of the prior mean goes through the matrix
/// determinant lemma, as `_logdet_plus_rank_one` of the Python class does:
///
/// ```text
/// ln det(Psi_m) = 2 sum of ln(L_ii)
///                 + ln(1 + (kappa m / kappa_m) |L^-1 (xbar - mu)|^2)
/// ```
///
/// A prior mean far from the data then cannot swamp `Psi + S`.
///
/// The Python class takes `S` as a difference of prefix sums of outer
/// products. That difference can come out indefinite to rounding, for
/// example in a constant regime at `1e8` next to one at 0, and the class
/// then projects it onto the positive semi-definite matrices. Here `S` is a
/// sum of positive semi-definite terms and is never formed by a
/// subtraction, so the factor keeps a positive diagonal and the model needs
/// no such fallback.
///
/// A row takes every observation minus the first one of its segments, and
/// `xbar` is relative to that one: data near `1e10` keep the precision of
/// data near 0. The Python class subtracts the mean of the whole series for
/// that, which rounds a regime far from that mean to its spacing of floats.
#[derive(Debug, Clone)]
pub struct SegmentMultivariateT {
    dims: usize,
    dof: f64,
    kappa: f64,
    mu: Vec<f64>,
    /// `dims` values per observation.
    data: Vec<f64>,
    /// The Cholesky factor of `Psi`, as its lower triangle by rows.
    factor: Vec<f64>,
    /// The sum of the logarithms of the diagonal of `factor`.
    log_diagonal: f64,
    /// `by_length[m]` is the part of `ln p` that depends on `m` only.
    by_length: Vec<f64>,
}

impl SegmentMultivariateT {
    /// The model of `data`, which holds one observation after the other,
    /// `mu.len()` values each. The prior has `dof` degrees of freedom, mean
    /// precision `kappa`, mean `mu` and scale matrix `psi` in row-major
    /// order: the arguments `dof0`, `kappa0`, `mu0` and `Psi0` of the Python
    /// class. Only the lower triangle of `psi` is read.
    ///
    /// # Errors
    ///
    /// - [`Error::BufferLength`] if `mu` is empty, `psi` does not hold
    ///   `mu.len()^2` values, or `data` is not a whole number of
    ///   observations.
    /// - [`Error::InvalidPrior`] unless `dof > mu.len() - 1` and `kappa > 0`,
    ///   both finite, and `mu` is finite and at a distance from the mean of
    ///   the data whose square is finite. Also for a `dof` so large that
    ///   the logarithm of its gamma function overflows.
    /// - [`Error::NotPositiveDefinite`] if `psi` has no Cholesky factor.
    /// - [`Error::EmptyData`] and [`Error::NonFiniteObservation`], whose
    ///   index counts observations.
    /// - [`Error::ScatterOverflow`] if the sum of the squared distances of
    ///   the observations to their mean is not finite.
    ///
    /// The Python class checks none of the prior parameters.
    pub fn new(data: &[f64], dof: f64, kappa: f64, mu: &[f64], psi: &[f64]) -> Result<Self, Error> {
        let dims = mu.len();
        if dims == 0 {
            return Err(Error::BufferLength {
                name: "mu",
                expected: 1,
                got: 0,
            });
        }
        if psi.len() != dims * dims {
            return Err(Error::BufferLength {
                name: "psi",
                expected: dims * dims,
                got: psi.len(),
            });
        }
        if data.len() % dims != 0 {
            return Err(Error::BufferLength {
                name: "data",
                expected: data.len().next_multiple_of(dims),
                got: data.len(),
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
        let square = cholesky(psi, dims).ok_or(Error::NotPositiveDefinite { name: "psi" })?;
        if data.is_empty() {
            return Err(Error::EmptyData);
        }
        if let Some(position) = data.iter().position(|x| !x.is_finite()) {
            return Err(Error::NonFiniteObservation {
                index: position / dims,
            });
        }

        let n = data.len() / dims;
        let mut mean = vec![0.0; dims];
        for x in data.chunks_exact(dims) {
            for (sum, value) in mean.iter_mut().zip(x) {
                *sum += value;
            }
        }
        for sum in &mut mean {
            *sum /= n as f64;
        }
        let scatter: f64 = data
            .chunks_exact(dims)
            .flat_map(|x| x.iter().zip(&mean).map(|(value, mean)| value - mean))
            .map(|distance| distance * distance)
            .sum();
        if !scatter.is_finite() {
            return Err(Error::ScatterOverflow);
        }
        let too_far = |(mean, mu): &(&f64, &f64)| {
            let distance = **mean - **mu;
            !(distance * distance * n as f64).is_finite()
        };
        if let Some((_, &value)) = mean.iter().zip(mu).find(too_far) {
            return Err(Error::InvalidPrior { name: "mu", value });
        }

        let mut factor = Vec::with_capacity(dims * (dims + 1) / 2);
        let mut log_diagonal = 0.0;
        for row in 0..dims {
            factor.extend_from_slice(&square[row * dims..=row * dims + row]);
            log_diagonal += square[row * dims + row].ln();
        }
        // The term `D (D - 1) / 4 ln(pi)` of `lmgamma_D` cancels in the
        // difference of the two.
        let log_gammas = |a: f64| -> f64 {
            (0..dims)
                .map(|j| libm::lgamma(a - 0.5 * j as f64))
                .sum::<f64>()
        };
        let d = dims as f64;
        let fixed = dof * log_diagonal - log_gammas(0.5 * dof) + 0.5 * d * kappa.ln();
        let by_length: Vec<f64> = (0..=n)
            .map(|m| {
                let m = m as f64;
                log_gammas(0.5 * (dof + m)) + fixed
                    - 0.5 * d * (kappa + m).ln()
                    - 0.5 * m * d * LN_PI
            })
            .collect();
        // `lgamma` overflows from a `dof` of about 5e305.
        if by_length.iter().any(|constant| !constant.is_finite()) {
            return Err(Error::InvalidPrior {
                name: "dof",
                value: dof,
            });
        }
        Ok(Self {
            dims,
            dof,
            kappa,
            mu: mu.to_vec(),
            data: data.to_vec(),
            factor,
            log_diagonal,
            by_length,
        })
    }

    /// The number of components of an observation.
    pub fn dims(&self) -> usize {
        self.dims
    }
}

impl SegmentLikelihood for SegmentMultivariateT {
    fn observations(&self) -> usize {
        self.data.len() / self.dims
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.observations() - start);
        let dims = self.dims;
        let triangle = self.factor.len();
        // The factor of `Psi + S`, the buffer its update is written to, the
        // sum of the segment, and the vectors of the update and of the
        // solve.
        let mut work = vec![0.0; 2 * triangle + 3 * dims];
        let (mut factor, rest) = work.split_at_mut(triangle);
        let (mut updated, rest) = rest.split_at_mut(triangle);
        let (sum, rest) = rest.split_at_mut(dims);
        let (vector, solved) = rest.split_at_mut(dims);
        factor.copy_from_slice(&self.factor);
        let mut log_diagonal = self.log_diagonal;

        let rows = self.data[start * dims..].chunks_exact(dims);
        // Observations and their sum are relative to this one.
        let first = &self.data[start * dims..][..dims];
        let constants = &self.by_length[1..];
        for (j, ((slot, x), constant)) in out.iter_mut().zip(rows).zip(constants).enumerate() {
            if j > 0 {
                let before = j as f64;
                let weight = (before / (before + 1.0)).sqrt();
                for k in 0..dims {
                    let y = x[k] - first[k];
                    vector[k] = weight * (y - sum[k] / before);
                    sum[k] += y;
                }
                log_diagonal = update_factor(factor, updated, vector);
                std::mem::swap(&mut factor, &mut updated);
            }
            let m = (j + 1) as f64;
            // Forward substitution: `solved = L^-1 (xbar - mu)`.
            let mut squared = 0.0;
            let mut row = 0;
            for i in 0..dims {
                let mut rest = sum[i] / m + (first[i] - self.mu[i]);
                for (entry, value) in factor[row..row + i].iter().zip(&*solved) {
                    rest -= entry * value;
                }
                let value = rest / factor[row + i];
                solved[i] = value;
                squared += value * value;
                row += i + 1;
            }
            let weight = self.kappa * m / (self.kappa + m);
            let log_det = 2.0 * log_diagonal + (weight * squared).ln_1p();
            let value = constant - 0.5 * (self.dof + m) * log_det;
            // NaN only where the solve overflowed: a prior mean so far from
            // the data, in units of `Psi`, that the square of the distance
            // is beyond `f64`.
            *slot = if value >= f64::NEG_INFINITY {
                value
            } else {
                f64::NEG_INFINITY
            };
        }
    }
}
