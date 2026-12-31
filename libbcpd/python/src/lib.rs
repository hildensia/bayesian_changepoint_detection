//! Python bindings of [`bcpd`]: the extension module `_native` of the Python
//! package `bayesian_changepoint_detection`, which runs it under
//! `backend="rust"`.
//!
//! The state of the online detector is `f32`, as in the Torch backend. The
//! offline recursions and `viterbi_changepoints` are `f64`. Series and
//! results cross the boundary as NumPy arrays. A C-contiguous float64 series
//! is read in place, and any other layout is copied once. A series has the
//! shape `(n, dims)`, one observation per row, and a likelihood is a tuple of
//! its name and its prior parameters (see [`Model`] and [`SegmentModel`]).
//! The Python package validates the data, and the constructors of [`bcpd`]
//! check the values of the prior.
//!
//! The native loops release the GIL. The online ones take it back every
//! [`CHUNK`] observations and the offline ones every [`ROWS`] rows, so that
//! Python can act on a signal such as Ctrl-C. `viterbi_changepoints` takes it
//! back every [`ROWS`] observations.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::borrow::Cow;

use bcpd::{
    ConstantHazard, Error, Hazard, LengthPrior, Likelihood, MultivariateT, NormalKnownVariance,
    PerDimension, Poisson, ProductSettings, Real, Rejection, SegmentFullCovariance,
    SegmentIndependentFeatures, SegmentLikelihood, SegmentMultivariateT,
    SegmentNormalKnownVariance, SegmentPoisson, SegmentStudentT, StudentT,
};
use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

type Detector = bcpd::OnlineDetector<f32, Rate, Model<f32>>;

/// The hazard of the extension: `constant_hazard(lam)` as the float `lam`,
/// or any other hazard as a float64 vector of its value at the run lengths
/// `0, 1, ...`.
#[derive(FromPyObject)]
enum RateArgument<'py> {
    // First, because an array of one value also converts to a float.
    Table(PyReadonlyArray1<'py, f64>),
    Lam(f64),
}

enum Rate {
    Constant(ConstantHazard),
    Table(Vec<f64>),
}

impl Rate {
    fn parse(hazard: &RateArgument<'_>) -> PyResult<Self> {
        match hazard {
            RateArgument::Lam(lam) => ConstantHazard::new(*lam)
                .map(Self::Constant)
                .map_err(value_error),
            RateArgument::Table(table) => Ok(Self::Table(contiguous(table).into_owned())),
        }
    }
}

impl Hazard for Rate {
    fn probability(&self, run_length: usize) -> f64 {
        match self {
            Self::Constant(hazard) => hazard.probability(run_length),
            Self::Table(table) => table.probability(run_length),
        }
    }

    fn run_lengths(&self) -> Option<usize> {
        match self {
            Self::Constant(hazard) => hazard.run_lengths(),
            Self::Table(table) => table.run_lengths(),
        }
    }
}

/// The online likelihoods of the extension, with their statistics in `T`. An
/// observation is a row of [`dims`](Model::dims) values, also for a
/// univariate model.
///
/// Python names one as a tuple: `("student_t", alpha, beta, kappa, mu)`,
/// `("normal_known_variance", variance, mu, prior_variance)`,
/// `("poisson", alpha, beta)` or
/// `("multivariate_t", dof, kappa, mu, scale_inv)`, where `mu` holds `dims`
/// floats and `scale_inv` the `dims * dims` entries of the inverse scale
/// matrix by rows.
enum Model<T: Real> {
    StudentT(StudentT<T>),
    NormalKnownVariance(NormalKnownVariance<T>),
    Poisson(Poisson<T>),
    MultivariateT(MultivariateT<T>),
}

impl<T: Real> Model<T> {
    fn parse(likelihood: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let name: String = likelihood.get_item(0)?.extract()?;
        let parameters = likelihood.get_slice(1, likelihood.len());
        match name.as_str() {
            "student_t" => {
                let (alpha, beta, kappa, mu) = parameters.extract()?;
                StudentT::new(alpha, beta, kappa, mu).map(Self::StudentT)
            }
            "normal_known_variance" => {
                let (variance, mu, prior_variance) = parameters.extract()?;
                NormalKnownVariance::new(variance, mu, prior_variance)
                    .map(Self::NormalKnownVariance)
            }
            "poisson" => {
                let (alpha, beta) = parameters.extract()?;
                Poisson::new(alpha, beta).map(Self::Poisson)
            }
            "multivariate_t" => {
                let (dof, kappa, mu, scale_inv): (f64, f64, Vec<f64>, Vec<f64>) =
                    parameters.extract()?;
                MultivariateT::new(dof, kappa, &mu, &scale_inv).map(Self::MultivariateT)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown likelihood {name:?}"
                )))
            }
        }
        .map_err(value_error)
    }

    /// The number of values of one observation.
    fn dims(&self) -> usize {
        match self {
            Self::StudentT(_) | Self::NormalKnownVariance(_) | Self::Poisson(_) => 1,
            Self::MultivariateT(model) => model.dims(),
        }
    }
}

impl<T: Real> Likelihood<T> for Model<T> {
    type Observation = [f64];

    fn check(&self, x: &[f64]) -> Result<(), Rejection> {
        match (self, x) {
            (Self::MultivariateT(model), _) => model.check(x),
            (Self::StudentT(model), [x]) => model.check(x),
            (Self::NormalKnownVariance(model), [x]) => model.check(x),
            (Self::Poisson(model), [x]) => model.check(x),
            _ => Err(Rejection::Dimension {
                expected: 1,
                got: x.len(),
            }),
        }
    }

    fn reserve(&mut self, run_lengths: usize) -> Result<(), Error> {
        match self {
            Self::StudentT(model) => model.reserve(run_lengths),
            Self::NormalKnownVariance(model) => model.reserve(run_lengths),
            Self::Poisson(model) => model.reserve(run_lengths),
            Self::MultivariateT(model) => model.reserve(run_lengths),
        }
    }

    fn run_lengths(&self) -> usize {
        match self {
            Self::StudentT(model) => model.run_lengths(),
            Self::NormalKnownVariance(model) => model.run_lengths(),
            Self::Poisson(model) => model.run_lengths(),
            Self::MultivariateT(model) => model.run_lengths(),
        }
    }

    fn log_predictive(&self, x: &[f64], out: &mut [T]) {
        match self {
            Self::StudentT(model) => model.log_predictive(&x[0], out),
            Self::NormalKnownVariance(model) => model.log_predictive(&x[0], out),
            Self::Poisson(model) => model.log_predictive(&x[0], out),
            Self::MultivariateT(model) => model.log_predictive(x, out),
        }
    }

    fn absorb(&mut self, x: &[f64], limit: usize) {
        match self {
            Self::StudentT(model) => model.absorb(&x[0], limit),
            Self::NormalKnownVariance(model) => model.absorb(&x[0], limit),
            Self::Poisson(model) => model.absorb(&x[0], limit),
            Self::MultivariateT(model) => model.absorb(x, limit),
        }
    }
}

/// Observations processed between two checks for a Python signal.
const CHUNK: usize = 256;

/// Rows of an offline pass, or observations of `viterbi_changepoints`,
/// between two checks for a Python signal.
const ROWS: usize = 64;

fn value_error(error: Error) -> PyErr {
    match error {
        Error::OutOfMemory { .. } => PyMemoryError::new_err(error.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn new_detector(
    hazard: &RateArgument<'_>,
    likelihood: &Bound<'_, PyTuple>,
    max_run_length: Option<usize>,
) -> PyResult<Detector> {
    let hazard = Rate::parse(hazard)?;
    let likelihood = Model::parse(likelihood)?;
    Detector::new(hazard, likelihood, max_run_length).map_err(value_error)
}

/// The rows of `data` in row-major order.
fn rows<'a>(data: &'a PyReadonlyArray2<'_, f64>) -> Cow<'a, [f64]> {
    // `as_slice` takes a Fortran-ordered array too, whose rows are not
    // contiguous.
    match data.as_slice() {
        Ok(slice) if data.is_c_contiguous() => Cow::Borrowed(slice),
        _ => Cow::Owned(data.as_array().iter().copied().collect()),
    }
}

/// Rejects `data` unless each of its rows holds `dims` values.
fn check_dims(data: &PyReadonlyArray2<'_, f64>, dims: usize) -> PyResult<()> {
    if data.shape()[1] == dims {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "data must have shape (n, {dims}), got {:?}",
        data.shape()
    )))
}

/// Rejects a likelihood tuple that has parameters after its name.
fn no_parameters(name: &str, parameters: &Bound<'_, PyTuple>) -> PyResult<()> {
    if parameters.is_empty() {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "the likelihood {name:?} takes no parameters, got {}",
        parameters.len()
    )))
}

fn contiguous<'a>(data: &'a PyReadonlyArray1<'_, f64>) -> Cow<'a, [f64]> {
    match data.as_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(data.as_array().to_vec()),
    }
}

/// Feeds the rows of `data` to `detector` without the GIL and returns the
/// MAP run length after each observation. `visit` receives the position in
/// `data` and the posterior after it.
fn feed(
    py: Python<'_>,
    detector: &mut Detector,
    data: &[f64],
    mut visit: impl FnMut(usize, &[f32]) + Send,
) -> PyResult<Vec<i64>> {
    let dims = detector.likelihood().dims();
    let mut map_run_lengths = Vec::with_capacity(data.len() / dims);
    for chunk in data.chunks(CHUNK * dims) {
        py.check_signals()?;
        py.detach(|| {
            for x in chunk.chunks_exact(dims) {
                visit(map_run_lengths.len(), detector.update(x)?);
                map_run_lengths.push(detector.map_run_length() as i64);
            }
            Ok(())
        })
        .map_err(value_error)?;
    }
    Ok(map_run_lengths)
}

/// Moves the part of a square matrix below the diagonal above it, and leaves
/// zeros below. What was above the diagonal is overwritten.
fn transpose_lower_triangle(matrix: &mut [f32], side: usize) {
    // One side of the copy walks down a column. Blocks keep the cache lines
    // that it touches in cache until the next row needs them.
    const BLOCK: usize = 32;
    for rows in (0..side).step_by(BLOCK) {
        for columns in (0..=rows).step_by(BLOCK) {
            for row in rows..(rows + BLOCK).min(side) {
                for column in columns..(columns + BLOCK).min(row) {
                    matrix[column * side + row] = matrix[row * side + column];
                    matrix[row * side + column] = 0.0;
                }
            }
        }
    }
}

/// Runs the detector over a series and writes the run-length matrix to `out`.
///
/// `data` holds `n` float64 observations, one per row. `out` is a
/// C-contiguous float32 array of shape `(n + 1, n + 1)`, and every entry of
/// it is overwritten: `out[r, t]` is `P(run length = r | the first t
/// observations)`. `hazard` is `lam` or a table of at least `n` values (see
/// [`RateArgument`]). Returns the MAP run length after `0, 1, ..., n`
/// observations, as int64.
#[pyfunction]
fn online_changepoint_detection<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    mut out: PyReadwriteArray2<'py, f32>,
    hazard: RateArgument<'py>,
    likelihood: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let mut detector = new_detector(&hazard, likelihood, None)?;
    check_dims(&data, detector.likelihood().dims())?;
    let data = rows(&data);
    let observations = data.len() / detector.likelihood().dims();
    let side = observations + 1;
    if out.shape() != [side, side] || !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "out must be C-contiguous with shape ({side}, {side}), got {:?}",
            out.shape()
        )));
    }
    let matrix = out.as_slice_mut()?;
    detector.reserve(observations).map_err(value_error)?;

    // One posterior per row first, because the rows are contiguous.
    matrix[0] = 1.0;
    let mut map_run_lengths = vec![0];
    map_run_lengths.extend(feed(py, &mut detector, &data, |t, posterior| {
        matrix[(t + 1) * side..][..posterior.len()].copy_from_slice(posterior);
    })?);
    py.detach(|| transpose_lower_triangle(matrix, side));
    Ok(PyArray1::from_vec(py, map_run_lengths))
}

/// The most probable sequence of run lengths of a series, with the scores in
/// float64.
///
/// `data` and `hazard` are those of `online_changepoint_detection`. Returns
/// the run length on the path after `0, 1, ..., n` observations, as int64,
/// and the log of the joint probability of the path and the series.
#[pyfunction]
fn viterbi_changepoints<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    hazard: RateArgument<'py>,
    likelihood: &Bound<'py, PyTuple>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, f64)> {
    let hazard = Rate::parse(&hazard)?;
    let likelihood = Model::<f64>::parse(likelihood)?;
    let dims = likelihood.dims();
    check_dims(&data, dims)?;
    let data = rows(&data);
    let path = interruptible(py, |interrupt| {
        bcpd::viterbi_changepoints_with(data.chunks_exact(dims), hazard, likelihood, interrupt)
    })?;
    let run_lengths = path.run_lengths().iter().map(|&r| r as i64).collect();
    Ok((PyArray1::from_vec(py, run_lengths), path.log_probability()))
}

/// Runs `compute` without the GIL. Its argument is the `interrupt` callback
/// of the functions of `bcpd` that take one, which reports a Python signal.
fn interruptible<T: Send>(
    py: Python<'_>,
    compute: impl FnOnce(&mut dyn FnMut() -> bool) -> Result<T, Error> + Send,
) -> PyResult<T> {
    let mut signal = None;
    let mut rows = 0;
    let result = py.detach(|| {
        compute(&mut || {
            rows += 1;
            if rows % ROWS == 0 {
                signal = Python::attach(|py| py.check_signals()).err();
            }
            signal.is_some()
        })
    });
    match signal {
        Some(raised) => Err(raised),
        None => result.map_err(value_error),
    }
}

/// The offline likelihoods of the extension, each on its series of shape
/// `(n, dims)`.
///
/// Python names one as a tuple. `("student_t", alpha, beta, kappa, mu)`,
/// `("normal_known_variance", variance, mu, prior_variance)` and
/// `("poisson", alpha, beta)` take any `dims` and give every dimension the
/// same prior. `("multivariate_t", dof, kappa, mu, psi)` has `mu` with `dims`
/// floats and `psi` with the `dims * dims` entries of the scale matrix by
/// rows. `("independent_features",)` and `("full_covariance",)` have no
/// parameters.
enum SegmentModel {
    StudentT(PerDimension<SegmentStudentT>),
    NormalKnownVariance(PerDimension<SegmentNormalKnownVariance>),
    Poisson(PerDimension<SegmentPoisson>),
    MultivariateT(SegmentMultivariateT),
    IndependentFeatures(SegmentIndependentFeatures),
    FullCovariance(SegmentFullCovariance),
}

impl SegmentModel {
    fn parse(likelihood: &Bound<'_, PyTuple>, data: &PyReadonlyArray2<'_, f64>) -> PyResult<Self> {
        let name: String = likelihood.get_item(0)?.extract()?;
        let parameters = likelihood.get_slice(1, likelihood.len());
        let dims = data.shape()[1];
        match name.as_str() {
            "student_t" => {
                let (alpha, beta, kappa, mu) = parameters.extract()?;
                PerDimension::new(&rows(data), dims, |column| {
                    SegmentStudentT::new(column, alpha, beta, kappa, mu)
                })
                .map(Self::StudentT)
            }
            "normal_known_variance" => {
                let (variance, mu, prior_variance) = parameters.extract()?;
                PerDimension::new(&rows(data), dims, |column| {
                    SegmentNormalKnownVariance::new(column, variance, mu, prior_variance)
                })
                .map(Self::NormalKnownVariance)
            }
            "poisson" => {
                let (alpha, beta) = parameters.extract()?;
                PerDimension::new(&rows(data), dims, |column| {
                    SegmentPoisson::new(column, alpha, beta)
                })
                .map(Self::Poisson)
            }
            "multivariate_t" => {
                let (dof, kappa, mu, psi): (f64, f64, Vec<f64>, Vec<f64>) = parameters.extract()?;
                check_dims(data, mu.len())?;
                SegmentMultivariateT::new(&rows(data), dof, kappa, &mu, &psi)
                    .map(Self::MultivariateT)
            }
            "independent_features" => {
                no_parameters(&name, &parameters)?;
                SegmentIndependentFeatures::new(&rows(data), dims).map(Self::IndependentFeatures)
            }
            "full_covariance" => {
                no_parameters(&name, &parameters)?;
                SegmentFullCovariance::new(&rows(data), dims).map(Self::FullCovariance)
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown likelihood {name:?}"
                )))
            }
        }
        .map_err(value_error)
    }
}

impl SegmentLikelihood for SegmentModel {
    fn observations(&self) -> usize {
        match self {
            Self::StudentT(model) => model.observations(),
            Self::NormalKnownVariance(model) => model.observations(),
            Self::Poisson(model) => model.observations(),
            Self::MultivariateT(model) => model.observations(),
            Self::IndependentFeatures(model) => model.observations(),
            Self::FullCovariance(model) => model.observations(),
        }
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        match self {
            Self::StudentT(model) => model.log_marginals(start, out),
            Self::NormalKnownVariance(model) => model.log_marginals(start, out),
            Self::Poisson(model) => model.log_marginals(start, out),
            Self::MultivariateT(model) => model.log_marginals(start, out),
            Self::IndependentFeatures(model) => model.log_marginals(start, out),
            Self::FullCovariance(model) => model.log_marginals(start, out),
        }
    }
}

fn length_prior(log_prior: &PyReadonlyArray1<'_, f64>) -> PyResult<LengthPrior> {
    LengthPrior::from_log_mass(&contiguous(log_prior)).map_err(value_error)
}

/// Fills the tables of the offline detector for a series.
///
/// `data` holds `n` float64 observations, one per row, and `log_prior` the
/// log prior mass of the segment lengths `1, 2, ...`, at least `n - 1` of
/// them. `q`, `p` and `pcp` are C-contiguous float64 arrays of shapes `(n,)`,
/// `(n, n)` and `(n - 1, n - 1)`, and every entry of them is overwritten.
#[pyfunction]
fn offline_changepoint_detection<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    log_prior: PyReadonlyArray1<'py, f64>,
    mut q: PyReadwriteArray1<'py, f64>,
    mut p: PyReadwriteArray2<'py, f64>,
    mut pcp: PyReadwriteArray2<'py, f64>,
    likelihood: &Bound<'py, PyTuple>,
) -> PyResult<()> {
    let n = data.shape()[0];
    let side = n.saturating_sub(1);
    let shapes = q.shape() == [n] && p.shape() == [n, n] && pcp.shape() == [side, side];
    // `as_slice_mut` takes a Fortran-ordered array too, and the rows would
    // be written as columns.
    if !shapes || !q.is_c_contiguous() || !p.is_c_contiguous() || !pcp.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "q, p and pcp must be C-contiguous with shapes ({n},), ({n}, {n}) and ({side}, {side}), got {:?}, {:?} and {:?}",
            q.shape(),
            p.shape(),
            pcp.shape()
        )));
    }
    let likelihood = SegmentModel::parse(likelihood, &data)?;
    let lengths = length_prior(&log_prior)?;
    let (q, p, pcp) = (q.as_slice_mut()?, p.as_slice_mut()?, pcp.as_slice_mut()?);
    interruptible(py, |interrupt| {
        bcpd::offline_changepoint_detection_into(
            &likelihood,
            &lengths,
            &ProductSettings::default(),
            q,
            p,
            pcp,
            interrupt,
        )
    })
}

/// The log posterior probability of a changepoint after each of the first
/// `n - 1` observations, as float64. The arguments are those of
/// `offline_changepoint_detection`.
#[pyfunction]
fn offline_changepoint_marginals<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f64>,
    log_prior: PyReadonlyArray1<'py, f64>,
    likelihood: &Bound<'py, PyTuple>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let likelihood = SegmentModel::parse(likelihood, &data)?;
    let lengths = length_prior(&log_prior)?;
    let marginals = interruptible(py, |interrupt| {
        bcpd::offline_changepoint_marginals_with(&likelihood, &lengths, interrupt)
    })?;
    Ok(PyArray1::from_vec(py, marginals))
}

/// One observation of [`OnlineDetector::update`]: a float for a model of
/// one dimension, or a float64 vector.
#[derive(FromPyObject)]
enum Observation<'py> {
    Scalar(f64),
    Vector(PyReadonlyArray1<'py, f64>),
}

/// The detector fed one observation, or one batch, at a time.
///
/// With `max_run_length = k` it keeps run lengths `0..=k` only. `hazard` is
/// `lam` or a table (see [`RateArgument`]). An update from `t` observations
/// reads the table at the run lengths up to `t`, or up to `k` with a bound,
/// and `extend_hazard` adds values to it. Any use from a second thread
/// during an update raises `RuntimeError`.
#[pyclass(module = "bayesian_changepoint_detection._native")]
struct OnlineDetector(Detector);

#[pymethods]
impl OnlineDetector {
    #[new]
    #[pyo3(signature = (hazard, likelihood, max_run_length=None))]
    fn new(
        hazard: RateArgument<'_>,
        likelihood: &Bound<'_, PyTuple>,
        max_run_length: Option<usize>,
    ) -> PyResult<Self> {
        new_detector(&hazard, likelihood, max_run_length).map(Self)
    }

    /// Appends the hazard at the next run lengths to the table.
    fn extend_hazard(&mut self, values: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        match self.0.hazard_mut() {
            Rate::Table(table) => {
                table.extend_from_slice(&contiguous(&values));
                Ok(())
            }
            Rate::Constant(_) => Err(PyValueError::new_err(
                "the hazard of this detector is constant and takes no table",
            )),
        }
    }

    /// The number of observations processed so far.
    #[getter]
    fn t(&self) -> usize {
        self.0.observations()
    }

    /// The most probable current run length.
    #[getter]
    fn map_run_length(&self) -> usize {
        self.0.map_run_length()
    }

    /// A copy of the posterior over run lengths `0, 1, ...`, as float32.
    fn run_length_posterior<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        PyArray1::from_slice(py, self.0.run_length_posterior())
    }

    /// Processes one observation and returns a copy of the new posterior. An
    /// observation that raises leaves the detector as it was.
    fn update<'py>(
        &mut self,
        py: Python<'py>,
        x: Observation<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let scalar;
        let x = match &x {
            Observation::Scalar(value) => {
                scalar = [*value];
                Cow::Borrowed(&scalar[..])
            }
            Observation::Vector(values) => contiguous(values),
        };
        let detector = &mut self.0;
        let posterior = py.detach(|| detector.update(&x)).map_err(value_error)?;
        Ok(PyArray1::from_slice(py, posterior))
    }

    /// Processes a float64 series of shape `(n, dims)` and returns the MAP
    /// run length after each observation, as int64. If an observation
    /// raises, the detector keeps the ones before it.
    fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        check_dims(&data, self.0.likelihood().dims())?;
        let data = rows(&data);
        let map_run_lengths = feed(py, &mut self.0, &data, |_, _| ())?;
        Ok(PyArray1::from_vec(py, map_run_lengths))
    }
}

/// The Rust backend of `bayesian_changepoint_detection` (experimental).
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(online_changepoint_detection, module)?)?;
    module.add_function(wrap_pyfunction!(viterbi_changepoints, module)?)?;
    module.add_function(wrap_pyfunction!(offline_changepoint_detection, module)?)?;
    module.add_function(wrap_pyfunction!(offline_changepoint_marginals, module)?)?;
    module.add_class::<OnlineDetector>()?;
    // `maturin develop` builds without optimization by default. The benchmark
    // reads this and refuses such a build.
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    module.add("BUILD_PROFILE", profile)
}
