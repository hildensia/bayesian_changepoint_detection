//! Python bindings of [`bcp_core`]: the extension module
//! `bayesian_changepoint_rust`, which the Python package
//! `bayesian_changepoint_detection` runs under `backend="rust"`.
//!
//! The state of the online detector is `f32`, as in the Torch backend, and
//! the offline recursions are `f64`. Series and results cross the boundary
//! as NumPy arrays. A contiguous float64 series is read in place, and any
//! other layout is copied once. The Python package validates the input, so
//! the checks here only keep a direct caller from undefined results.
//!
//! The native loops release the GIL. The online ones take it back every
//! [`CHUNK`] observations and the offline ones every [`ROWS`] rows, so that
//! Python can act on a signal such as Ctrl-C.

#![deny(unsafe_code)]
#![warn(missing_docs)]

use std::borrow::Cow;

use bcp_core::{ConstantHazard, Error, LengthPrior, ProductSettings, SegmentStudentT, StudentT};
use numpy::{
    PyArray1, PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

type Detector = bcp_core::OnlineDetector<f32, ConstantHazard, StudentT<f32>>;

/// Observations processed between two checks for a Python signal.
const CHUNK: usize = 256;

/// Rows of an offline pass between two checks for a Python signal.
const ROWS: usize = 64;

fn value_error(error: Error) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn new_detector(
    lam: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
    mu: f64,
    max_run_length: Option<usize>,
) -> PyResult<Detector> {
    let build = || {
        let hazard = ConstantHazard::new(lam)?;
        let likelihood = StudentT::new(alpha, beta, kappa, mu)?;
        Detector::new(hazard, likelihood, max_run_length)
    };
    build().map_err(value_error)
}

fn contiguous<'a>(data: &'a PyReadonlyArray1<'_, f64>) -> Cow<'a, [f64]> {
    match data.as_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(data.as_array().to_vec()),
    }
}

/// Feeds `data` to `detector` without the GIL and returns the MAP run length
/// after each observation. `visit` receives the position in `data` and the
/// posterior after it.
fn feed(
    py: Python<'_>,
    detector: &mut Detector,
    data: &[f64],
    mut visit: impl FnMut(usize, &[f32]) + Send,
) -> PyResult<Vec<i64>> {
    let mut map_run_lengths = Vec::with_capacity(data.len());
    for chunk in data.chunks(CHUNK) {
        py.check_signals()?;
        py.detach(|| {
            for x in chunk {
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
/// `data` holds `n` float64 observations. `out` is a C-contiguous float32
/// array of shape `(n + 1, n + 1)`, and every entry of it is overwritten:
/// `out[r, t]` is `P(run length = r | the first t observations)`. Returns
/// the MAP run length after `0, 1, ..., n` observations, as int64.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn online_changepoint_detection<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    mut out: PyReadwriteArray2<'py, f32>,
    lam: f64,
    alpha: f64,
    beta: f64,
    kappa: f64,
    mu: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let data = contiguous(&data);
    let side = data.len() + 1;
    if out.shape() != [side, side] || !out.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "out must be C-contiguous with shape ({side}, {side}), got {:?}",
            out.shape()
        )));
    }
    let matrix = out.as_slice_mut()?;
    let mut detector = new_detector(lam, alpha, beta, kappa, mu, None)?;
    detector.reserve(data.len()).map_err(value_error)?;

    // One posterior per row first, because the rows are contiguous.
    matrix[0] = 1.0;
    let mut map_run_lengths = vec![0];
    map_run_lengths.extend(feed(py, &mut detector, &data, |t, posterior| {
        matrix[(t + 1) * side..][..posterior.len()].copy_from_slice(posterior);
    })?);
    py.detach(|| transpose_lower_triangle(matrix, side));
    Ok(PyArray1::from_vec(py, map_run_lengths))
}

/// Runs `compute` without the GIL. Its argument is the `interrupt` callback
/// of the offline functions of `bcp_core`, which reports a Python signal.
fn offline<T: Send>(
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
        None => result.map_err(|error| match error {
            Error::OutOfMemory { .. } => PyMemoryError::new_err(error.to_string()),
            other => value_error(other),
        }),
    }
}

fn offline_model(
    data: &[f64],
    log_prior: &PyReadonlyArray1<'_, f64>,
    prior: [f64; 4],
) -> PyResult<(SegmentStudentT, LengthPrior)> {
    let [alpha, beta, kappa, mu] = prior;
    let likelihood = SegmentStudentT::new(data, alpha, beta, kappa, mu).map_err(value_error)?;
    let lengths = LengthPrior::from_log_mass(&contiguous(log_prior)).map_err(value_error)?;
    Ok((likelihood, lengths))
}

/// Fills the tables of the offline detector for a series.
///
/// `data` holds `n` float64 observations and `log_prior` the log prior mass
/// of the segment lengths `1, 2, ...`, at least `n - 1` of them. `q`, `p`
/// and `pcp` are C-contiguous float64 arrays of shapes `(n,)`, `(n, n)` and
/// `(n - 1, n - 1)`, and every entry of them is overwritten.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn offline_changepoint_detection<'py>(
    py: Python<'py>,
    data: PyReadonlyArray1<'py, f64>,
    log_prior: PyReadonlyArray1<'py, f64>,
    mut q: PyReadwriteArray1<'py, f64>,
    mut p: PyReadwriteArray2<'py, f64>,
    mut pcp: PyReadwriteArray2<'py, f64>,
    alpha: f64,
    beta: f64,
    kappa: f64,
    mu: f64,
) -> PyResult<()> {
    let data = contiguous(&data);
    let n = data.len();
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
    let (likelihood, lengths) = offline_model(&data, &log_prior, [alpha, beta, kappa, mu])?;
    let (q, p, pcp) = (q.as_slice_mut()?, p.as_slice_mut()?, pcp.as_slice_mut()?);
    offline(py, |interrupt| {
        bcp_core::offline_changepoint_detection_into(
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
    data: PyReadonlyArray1<'py, f64>,
    log_prior: PyReadonlyArray1<'py, f64>,
    alpha: f64,
    beta: f64,
    kappa: f64,
    mu: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let data = contiguous(&data);
    let (likelihood, lengths) = offline_model(&data, &log_prior, [alpha, beta, kappa, mu])?;
    let marginals = offline(py, |interrupt| {
        bcp_core::offline_changepoint_marginals_with(&likelihood, &lengths, interrupt)
    })?;
    Ok(PyArray1::from_vec(py, marginals))
}

/// The detector fed one observation, or one batch, at a time.
///
/// With `max_run_length = k` it keeps run lengths `0..=k` only. Any use from
/// a second thread during an update raises `RuntimeError`.
#[pyclass(module = "bayesian_changepoint_rust")]
struct OnlineDetector(Detector);

#[pymethods]
impl OnlineDetector {
    #[new]
    #[pyo3(signature = (lam, alpha, beta, kappa, mu, max_run_length=None))]
    fn new(
        lam: f64,
        alpha: f64,
        beta: f64,
        kappa: f64,
        mu: f64,
        max_run_length: Option<usize>,
    ) -> PyResult<Self> {
        new_detector(lam, alpha, beta, kappa, mu, max_run_length).map(Self)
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
    fn update<'py>(&mut self, py: Python<'py>, x: f64) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let detector = &mut self.0;
        let posterior = py.detach(|| detector.update(&x)).map_err(value_error)?;
        Ok(PyArray1::from_slice(py, posterior))
    }

    /// Processes a float64 series and returns the MAP run length after each
    /// observation, as int64. If an observation raises, the detector keeps
    /// the ones before it.
    fn update_many<'py>(
        &mut self,
        py: Python<'py>,
        data: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let map_run_lengths = feed(py, &mut self.0, &contiguous(&data), |_, _| ())?;
        Ok(PyArray1::from_vec(py, map_run_lengths))
    }
}

/// The Rust backend of `bayesian_changepoint_detection` (experimental).
#[pymodule]
fn bayesian_changepoint_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(online_changepoint_detection, module)?)?;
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
