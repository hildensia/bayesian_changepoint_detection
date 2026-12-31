//! Parity of the crate with its references. The fixtures in
//! `tests/fixtures/` come from `libbcpd/tools/make_fixtures.py`.
//!
//! - `math`: independent mathematics (`scipy` densities, an enumeration of
//!   all segmentations).
//! - `numpy_reference`: the float64 NumPy recursion of the Python suite.
//! - `torch`: pins agreement with the Torch backend, whose state is
//!   float32.
//! - `contract`: the semantics and the error cases of the Python API.
//! - `offline`: the offline recursions against independent mathematics and Torch.
//! - `multivariate`: the multivariate Student-t model against all three
//!   kinds of reference, and its contract.
//! - `scalar`: the Normal model with known variance and the Poisson model
//!   against independent mathematics, and their contract.
//! - `viterbi`: the most probable run-length path against an enumeration of
//!   all segmentations, and its contract.
//!
//! Every tolerance is a constant next to the largest difference measured
//! when it was set. Run with `--nocapture` to print the current ones.

mod contract;
mod fixture;
mod math;
mod multivariate;
mod numpy_reference;
mod offline;
mod scalar;
mod torch;
mod viterbi;
