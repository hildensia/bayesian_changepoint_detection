//! A univariate segment model on each dimension of a multivariate series.

use crate::error::Error;
use crate::segment::SegmentLikelihood;

/// One univariate model per dimension of a series, with the dimensions
/// independent: the log marginal likelihood of a segment is the sum of the
/// log marginal likelihoods of its dimensions.
///
/// The Python classes `offline_likelihoods.StudentT`, `NormalKnownVariance`
/// and `Poisson` treat data of shape `[T, D]` this way, with one prior for
/// every dimension. With one dimension the values are those of the model
/// itself.
#[derive(Debug, Clone)]
pub struct PerDimension<L> {
    models: Vec<L>,
}

/// The observation that an error names.
fn position(error: &Error) -> Option<usize> {
    match error {
        Error::NonFiniteObservation { index } | Error::NotACount { index } => Some(*index),
        _ => None,
    }
}

impl<L: SegmentLikelihood> PerDimension<L> {
    /// The models of `data`, which holds one observation after the other,
    /// `dims` values each. `model` makes the model of one dimension from
    /// the values of that dimension.
    ///
    /// # Errors
    ///
    /// - [`Error::ZeroDimensions`] if `dims` is 0.
    /// - [`Error::BufferLength`] if `data` is not a whole number of
    ///   observations.
    /// - An error of `model`. If it names an observation, it is the error
    ///   of the first such observation over all the dimensions. Any other
    ///   error is that of the first dimension that has one.
    pub fn new(
        data: &[f64],
        dims: usize,
        mut model: impl FnMut(&[f64]) -> Result<L, Error>,
    ) -> Result<Self, Error> {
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
        let mut column = Vec::with_capacity(data.len() / dims);
        let mut models = Vec::with_capacity(dims);
        let mut earliest: Option<(usize, Error)> = None;
        for dimension in 0..dims {
            column.clear();
            column.extend(data.iter().skip(dimension).step_by(dims));
            match model(&column) {
                Ok(model) => models.push(model),
                Err(error) => match position(&error) {
                    Some(index) if earliest.as_ref().is_none_or(|(first, _)| index < *first) => {
                        earliest = Some((index, error));
                    }
                    Some(_) => {}
                    None => return Err(error),
                },
            }
        }
        match earliest {
            Some((_, error)) => Err(error),
            None => Ok(Self { models }),
        }
    }

    /// The number of values of one observation.
    pub fn dims(&self) -> usize {
        self.models.len()
    }
}

impl<L: SegmentLikelihood> SegmentLikelihood for PerDimension<L> {
    fn observations(&self) -> usize {
        self.models[0].observations()
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        let (first, rest) = self.models.split_first().expect("dims is at least 1");
        first.log_marginals(start, out);
        if rest.is_empty() {
            return;
        }
        // No value is `+inf`, so a sum is finite or `-inf`.
        let mut row = vec![0.0; out.len()];
        for model in rest {
            model.log_marginals(start, &mut row);
            for (total, value) in out.iter_mut().zip(&row) {
                *total += value;
            }
        }
    }
}
