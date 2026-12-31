//! Independent mathematics. Nothing here shares code or a recursion with
//! the crate or with the Python detectors.

use bcpd::{
    online_changepoint_detection, ConstantHazard, Hazard, Likelihood, Real, RunLengthPosterior,
};

use crate::fixture::{check, Fixture};

/// Measured: 3.2e-16 relative.
const LGAMMA_RELATIVE: f64 = 1e-13;
/// Log predictive densities against `scipy.stats.t`. Measured: 3.6e-15.
const PREDICTIVE_F64: f64 = 1e-11;
/// Measured: 5.2e-7.
const PREDICTIVE_F32: f64 = 5e-5;
/// Posterior probabilities against the enumeration. Measured: 2.2e-15.
const ENUMERATION_F64: f64 = 1e-12;
/// Measured: 7.4e-8.
const ENUMERATION_F32: f64 = 5e-6;

/// `libm::lgamma`, the crate's one dependency, against `scipy.special.gammaln`.
#[test]
fn lgamma_matches_scipy() {
    let fixture = Fixture::load("math_lgamma");
    let worst = fixture
        .values("x")
        .iter()
        .zip(fixture.values("lgamma"))
        .map(|(&x, &expected)| (libm::lgamma(x) - expected).abs() / expected.abs().max(1.0))
        .fold(0.0, f64::max);
    check("lgamma against scipy", worst, LGAMMA_RELATIVE);
}

/// The log predictive of every run length at every step against
/// `scipy.stats.t.logpdf` on the closed-form posterior of the segment.
fn predictive_error<T: Real>(name: &str) -> f64 {
    let fixture = Fixture::load(name);
    let mut model = fixture.student_t::<T>();
    let mut worst = 0.0_f64;
    for (t, x) in fixture.values("data").iter().enumerate() {
        let expected = fixture.values(&format!("logpdf.{t}"));
        assert_eq!(model.run_lengths(), expected.len());
        let mut actual = vec![T::ZERO; expected.len()];
        model.log_predictive(x, &mut actual);
        for (a, e) in actual.iter().zip(expected) {
            worst = worst.max((a.to_f64() - e).abs());
        }
        model.absorb(x, usize::MAX);
    }
    worst
}

#[test]
fn log_predictive_matches_scipy() {
    for name in ["math_predictive_library", "math_predictive_odd"] {
        check(
            &format!("{name} f64"),
            predictive_error::<f64>(name),
            PREDICTIVE_F64,
        );
        check(
            &format!("{name} f32"),
            predictive_error::<f32>(name),
            PREDICTIVE_F32,
        );
    }
}

/// `H(r) = 1 / (r + 2)`, as in `make_fixtures.py`.
struct Harmonic;

impl Hazard for Harmonic {
    fn probability(&self, run_length: usize) -> f64 {
        1.0 / (run_length as f64 + 2.0)
    }
}

fn enumeration_error<T: Real, H: Hazard>(name: &str, hazard: H) -> f64 {
    let fixture = Fixture::load(name);
    let data = fixture.values("data");
    let result: RunLengthPosterior<T> =
        online_changepoint_detection(data, hazard, fixture.student_t::<T>(), None).unwrap();
    let mut worst = 0.0_f64;
    for t in 0..=data.len() {
        let expected = fixture.values(&format!("col.{t}"));
        assert_eq!(result.column(t).len(), expected.len());
        for (a, e) in result.column(t).iter().zip(expected) {
            worst = worst.max((a.to_f64() - e).abs());
        }
    }
    worst
}

#[test]
fn posterior_matches_the_enumeration_of_all_segmentations() {
    let constant = || ConstantHazard::new(4.0).unwrap();
    let name = "math_enumeration_constant";
    check(
        "constant hazard f64",
        enumeration_error::<f64, _>(name, constant()),
        ENUMERATION_F64,
    );
    check(
        "constant hazard f32",
        enumeration_error::<f32, _>(name, constant()),
        ENUMERATION_F32,
    );
    let name = "math_enumeration_varying";
    check(
        "varying hazard f64",
        enumeration_error::<f64, _>(name, Harmonic),
        ENUMERATION_F64,
    );
    check(
        "varying hazard f32",
        enumeration_error::<f32, _>(name, Harmonic),
        ENUMERATION_F32,
    );
    // The same hazard as a table of its values, one per observation.
    let observations = Fixture::load(name).values("data").len();
    let table: Vec<f64> = (0..observations).map(|r| Harmonic.probability(r)).collect();
    check(
        "table of hazards f64",
        enumeration_error::<f64, _>(name, table.as_slice()),
        ENUMERATION_F64,
    );
    check(
        "table of hazards f32",
        enumeration_error::<f32, _>(name, table),
        ENUMERATION_F32,
    );
}
