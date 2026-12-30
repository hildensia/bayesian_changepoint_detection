//! The multivariate Student-t model: independent mathematics, the Torch
//! backend, and the contract of the Python class.

use bcp_core::{
    online_changepoint_detection, ConstantHazard, Error, Hazard, Likelihood, MultivariateT,
    OnlineDetector, Real, RunLengthPosterior, StudentT,
};

use crate::fixture::{check, Fixture};

/// Log predictive densities against `scipy.stats.multivariate_t`.
/// Measured: 1.4e-14.
const PREDICTIVE_F64: f64 = 1e-11;
/// Measured: 2.7e-6.
const PREDICTIVE_F32: f64 = 5e-5;
/// Posterior probabilities against the enumeration. Measured: 1.5e-14.
const ENUMERATION_F64: f64 = 1e-12;
/// Measured: 2.3e-7.
const ENUMERATION_F32: f64 = 5e-6;

fn model<T: Real>(fixture: &Fixture) -> MultivariateT<T> {
    MultivariateT::new(
        fixture.scalar("dof"),
        fixture.scalar("kappa"),
        fixture.values("mu"),
        fixture.values("scale_inv"),
    )
    .expect("a valid prior")
}

fn rows(fixture: &Fixture) -> std::slice::ChunksExact<'_, f64> {
    fixture
        .values("data")
        .chunks_exact(fixture.scalar("dims") as usize)
}

/// The detector on the fixture's series, prior and constant hazard.
fn run<T: Real>(fixture: &Fixture, max_run_length: Option<usize>) -> RunLengthPosterior<T> {
    online_changepoint_detection(
        rows(fixture),
        ConstantHazard::new(fixture.scalar("lam")).expect("a valid hazard"),
        model::<T>(fixture),
        max_run_length,
    )
    .expect("the detector runs")
}

/// The largest difference between the log predictive of every run length
/// and `logpdf.<t>`, at the steps `t` that the fixture stores.
fn predictive_error<T: Real>(name: &str) -> f64 {
    let fixture = Fixture::load(name);
    let mut model = model::<T>(&fixture);
    let mut worst = 0.0_f64;
    for (t, x) in rows(&fixture).enumerate() {
        if let Some(expected) = fixture.get(&format!("logpdf.{t}")) {
            assert_eq!(model.run_lengths(), expected.len());
            let mut actual = vec![T::ZERO; expected.len()];
            model.log_predictive(x, &mut actual);
            for (a, e) in actual.iter().zip(expected) {
                worst = worst.max((a.to_f64() - e).abs());
            }
        }
        model.absorb(x, usize::MAX);
    }
    worst
}

/// `scipy.stats.multivariate_t.logpdf` on the closed-form posterior of each
/// segment.
#[test]
fn log_predictive_matches_scipy() {
    for name in ["math_mv_predictive_default", "math_mv_predictive_odd"] {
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

/// Differences of segment marginals whose sums and determinants are exact
/// rationals, at offsets up to 1e10.
#[test]
fn log_predictive_matches_exact_arithmetic_far_from_zero() {
    for (offset, size) in [("1e04", 1e4), ("1e06", 1e6), ("1e08", 1e8), ("1e10", 1e10)] {
        // The prior mean at the data. Measured: 2.4e-13 and 8.0e-7.
        let name = format!("math_mv_exact_{offset}_data");
        check(&format!("{name} f64"), predictive_error::<f64>(&name), 1e-9);
        check(&format!("{name} f32"), predictive_error::<f32>(&name), 5e-5);
        // The prior mean at 0. The mean of a run then lies between 0 and
        // the offset, where the spacing of `f64` is 1e-16 times the offset,
        // and the density moves by that much. Measured: 7.9e-13, 5.9e-11,
        // 1.9e-8 and 9.7e-7.
        let name = format!("math_mv_exact_{offset}_zero");
        let tolerance = 1e-15 * size;
        check(
            &format!("{name} f64"),
            predictive_error::<f64>(&name),
            tolerance,
        );
        // The same with the spacing of `f32`, 1e-7 times the offset.
        // Measured: 5.4e-4, 0.085, 4.4 and 6.5.
        check(
            &format!("{name} f32"),
            predictive_error::<f32>(&name),
            1e-6 * size,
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
    let result: RunLengthPosterior<T> =
        online_changepoint_detection(rows(&fixture), hazard, model::<T>(&fixture), None).unwrap();
    let mut worst = 0.0_f64;
    for t in 0..=result.observations() {
        let expected = fixture.values(&format!("col.{t}"));
        assert_eq!(result.column(t).len(), expected.len());
        for (a, e) in result.column(t).iter().zip(expected) {
            worst = worst.max((a.to_f64() - e).abs());
        }
    }
    worst
}

/// Every segmentation of 8 observations, with exact segment marginals.
#[test]
fn posterior_matches_the_enumeration_of_all_segmentations() {
    let constant = || ConstantHazard::new(4.0).unwrap();
    let name = "math_mv_enumeration_constant";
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
    let name = "math_mv_enumeration_varying";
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
}

/// Largest absolute difference of a posterior probability from Torch, with
/// the crate in either precision. Torch's float32 rounding sets it.
/// Measured: 5.2e-6 with `f32` state, 2.7e-6 with `f64` state.
const AGAINST_TORCH: f64 = 5e-5;
/// The crate with `f64` state against the float64 scipy recursion.
/// Measured: 9.3e-15.
const F64_AGAINST_F64: f64 = 1e-10;
/// The crate with `f32` state against the same recursion. Measured: 2.8e-6.
const F32_AGAINST_F64: f64 = 5e-5;

fn against_torch<T: Real>(name: &str, precision: &str, against_f64: f64) {
    let fixture = Fixture::load(name);
    // The Torch streaming class and the Torch batch function agree bit for
    // bit, so one comparison covers both.
    assert_eq!(fixture.scalar("streaming_equals_batch"), 1.0);
    let bound = Some(fixture.scalar("max_run_length") as usize);

    let result: RunLengthPosterior<T> = run(&fixture, None);
    check(
        &format!("{name} {precision} against Torch"),
        fixture.column_error(&result, ""),
        AGAINST_TORCH,
    );
    assert_eq!(fixture.map_mismatches(&result, ""), 0, "{name} {precision}");
    check(
        &format!("{name} {precision} against float64"),
        fixture.column_error(&result, "f64."),
        against_f64,
    );

    let bounded: RunLengthPosterior<T> = run(&fixture, bound);
    check(
        &format!("{name} {precision} bounded against Torch"),
        fixture.column_error(&bounded, "bounded."),
        AGAINST_TORCH,
    );
    assert_eq!(
        fixture.map_mismatches(&bounded, "bounded."),
        0,
        "{name} {precision} bounded"
    );
    check(
        &format!("{name} {precision} bounded against float64"),
        fixture.column_error(&bounded, "f64.bounded."),
        against_f64,
    );
}

#[test]
fn posterior_agrees_with_torch_and_with_float64() {
    for name in [
        "torch_mv_benchmark_240",
        "torch_mv_offset_1e6",
        "torch_mv_one_dimension",
    ] {
        against_torch::<f32>(name, "f32", F32_AGAINST_F64);
        against_torch::<f64>(name, "f64", F64_AGAINST_F64);
    }
}

/// In one dimension the Normal-Wishart model with `dof = 2 alpha` and
/// `scale_inv = 2 beta` is the Normal-Gamma model of `StudentT`.
#[test]
fn one_dimension_is_the_univariate_model() {
    let fixture = Fixture::load("torch_mv_one_dimension");
    let data = fixture.values("data");
    let hazard = ConstantHazard::new(fixture.scalar("lam")).unwrap();
    let univariate = StudentT::<f64>::new(
        fixture.scalar("dof") / 2.0,
        fixture.scalar("scale_inv") / 2.0,
        fixture.scalar("kappa"),
        fixture.scalar("mu"),
    )
    .unwrap();
    let expected: RunLengthPosterior<f64> =
        online_changepoint_detection(data, hazard, univariate, None).unwrap();
    let actual: RunLengthPosterior<f64> = run(&fixture, None);
    let worst = (0..=data.len())
        .flat_map(|t| actual.column(t).iter().zip(expected.column(t)))
        .map(|(a, e)| (a - e).abs())
        .fold(0.0, f64::max);
    // Measured: 4.4e-16.
    check("one dimension against StudentT", worst, 1e-12);
}

fn identity(dims: usize) -> Vec<f64> {
    (0..dims * dims)
        .map(|i| if i % (dims + 1) == 0 { 1.0 } else { 0.0 })
        .collect()
}

#[test]
fn a_prior_that_is_no_distribution_is_rejected() {
    let new = |dof, kappa, mu: &[f64], scale_inv: &[f64]| {
        MultivariateT::<f32>::new(dof, kappa, mu, scale_inv).err()
    };
    let eye = identity(2);
    assert_eq!(new(3.0, 1.0, &[0.0, 0.0], &eye), None);
    // The predictive has `dof - dims + 1` degrees of freedom.
    for dof in [1.0, 0.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            new(dof, 1.0, &[0.0, 0.0], &eye),
            Some(Error::InvalidPrior { name: "dof", .. })
        ));
    }
    assert_eq!(new(1.5, 1.0, &[0.0, 0.0], &eye), None);
    for kappa in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            new(3.0, kappa, &[0.0, 0.0], &eye),
            Some(Error::InvalidPrior { name: "kappa", .. })
        ));
    }
    assert!(matches!(
        new(3.0, 1.0, &[0.0, f64::NAN], &eye),
        Some(Error::InvalidPrior { name: "mu", .. })
    ));
    let not_positive_definite = Some(Error::NotPositiveDefinite { name: "scale_inv" });
    for scale_inv in [
        [1.0, 0.0, 2.0, 1.0],
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, -1.0],
        [1.0, 0.0, f64::NAN, 1.0],
        // Positive definite in `f64`, with a pivot below the smallest `f32`.
        [1e-100, 0.0, 0.0, 1.0],
    ] {
        assert_eq!(
            new(3.0, 1.0, &[0.0, 0.0], &scale_inv),
            not_positive_definite
        );
    }
    // Only the lower triangle is read.
    assert_eq!(new(3.0, 1.0, &[0.0, 0.0], &[1.0, f64::NAN, 0.5, 1.0]), None);
    assert_eq!(
        new(3.0, 1.0, &[], &[]),
        Some(Error::BufferLength {
            name: "mu",
            expected: 1,
            got: 0
        })
    );
    assert_eq!(
        new(3.0, 1.0, &[0.0, 0.0], &[1.0, 0.0, 1.0]),
        Some(Error::BufferLength {
            name: "scale_inv",
            expected: 4,
            got: 3
        })
    );
}

fn detector(
    max_run_length: Option<usize>,
) -> OnlineDetector<f32, ConstantHazard, MultivariateT<f32>> {
    let model = MultivariateT::new(3.0, 1.0, &[0.0, 0.0], &identity(2)).unwrap();
    OnlineDetector::new(ConstantHazard::new(20.0).unwrap(), model, max_run_length).unwrap()
}

#[test]
fn a_rejected_observation_leaves_the_detector_as_it_was() {
    let mut detector = detector(None);
    detector.update(&[0.1, -0.2]).unwrap();
    detector.update(&[0.3, 0.2]).unwrap();
    let before = detector.run_length_posterior().to_vec();
    assert_eq!(
        detector.update(&[0.1, f64::NAN]).err(),
        Some(Error::NonFiniteObservation { index: 2 })
    );
    assert_eq!(
        detector.update(&[0.1, f64::INFINITY]).err(),
        Some(Error::NonFiniteObservation { index: 2 })
    );
    for (wrong, got) in [(&[0.1][..], 1), (&[0.1, 0.2, 0.3][..], 3), (&[][..], 0)] {
        assert_eq!(
            detector.update(wrong).err(),
            Some(Error::ObservationDimension {
                index: 2,
                expected: 2,
                got
            })
        );
    }
    assert_eq!(detector.observations(), 2);
    assert_eq!(detector.run_length_posterior(), before);

    let mut reference = self::detector(None);
    reference.update(&[0.1, -0.2]).unwrap();
    reference.update(&[0.3, 0.2]).unwrap();
    assert_eq!(
        detector.update(&[0.2, 0.1]).unwrap(),
        reference.update(&[0.2, 0.1]).unwrap()
    );
}

#[test]
fn the_batch_function_rejects_a_bad_series_before_it_runs() {
    let hazard = ConstantHazard::new(20.0).unwrap();
    let model = || MultivariateT::<f32>::new(3.0, 1.0, &[0.0, 0.0], &identity(2)).unwrap();
    let run = |data: &[f64], dims: usize| {
        online_changepoint_detection::<f32, _, _>(data.chunks(dims), hazard, model(), None).err()
    };
    assert_eq!(run(&[], 2), Some(Error::EmptyData));
    assert_eq!(
        run(&[0.0, 0.1, 0.2, f64::NAN], 2),
        Some(Error::NonFiniteObservation { index: 1 })
    );
    assert_eq!(
        run(&[0.0, 0.1, 0.2], 2),
        Some(Error::ObservationDimension {
            index: 1,
            expected: 2,
            got: 1
        })
    );
    assert_eq!(run(&[0.0, 0.1, 0.2, 0.3], 2), None);
}

#[test]
fn a_used_likelihood_is_rejected() {
    let mut model = MultivariateT::<f32>::new(3.0, 1.0, &[0.0, 0.0], &identity(2)).unwrap();
    model.absorb(&[0.5, 0.5], usize::MAX);
    let hazard = ConstantHazard::new(20.0).unwrap();
    assert_eq!(
        OnlineDetector::new(hazard, model, None).err(),
        Some(Error::UsedLikelihood)
    );
}

#[test]
fn posterior_means_are_in_the_units_of_the_data() {
    let model = MultivariateT::<f32>::new(3.0, 1.0, &[5.0, -5.0], &identity(2)).unwrap();
    let hazard = ConstantHazard::new(40.0).unwrap();
    let mut detector = OnlineDetector::new(hazard, model, None).unwrap();
    assert_eq!(detector.likelihood().dims(), 2);
    assert_eq!(
        detector.likelihood().posterior_mean(0),
        Some(vec![5.0, -5.0])
    );
    assert_eq!(detector.likelihood().posterior_mean(1), None);
    detector.update(&[1e6, 2e6]).unwrap();
    // Run length 0 is the prior, run length 1 has seen one point.
    assert_eq!(
        detector.likelihood().posterior_mean(0),
        Some(vec![5.0, -5.0])
    );
    let mean = detector.likelihood().posterior_mean(1).unwrap();
    assert!((mean[0] - (5.0 + 1e6) / 2.0).abs() < 0.1, "{mean:?}");
    assert!((mean[1] - (-5.0 + 2e6) / 2.0).abs() < 0.2, "{mean:?}");
}

/// A residual whose square is beyond `f32` gives the run probability 0 and
/// not NaN, at that observation and after it.
#[test]
fn an_overflow_drops_the_run_and_keeps_the_posterior() {
    let mut detector = detector(None);
    detector.update(&[0.0, 0.0]).unwrap();
    assert_eq!(
        detector.update(&[1e30, 0.0]).err(),
        Some(Error::DegeneratePosterior { index: 1 })
    );
    // The detector is as it was, and goes on.
    let posterior = detector.update(&[0.1, 0.1]).unwrap();
    assert!((posterior.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

/// The model is equivariant to the unit of the data: data times `c` with
/// `scale_inv` times `c^2` have the posterior of `c = 1`. At these units the
/// squares of the factor's entries leave the range of `f32`, and the entries
/// do not.
#[test]
fn the_posterior_does_not_depend_on_the_unit_of_the_data() {
    let rows = [[0.3, -0.1], [0.2, 0.4], [2.5, 1.5], [2.4, 1.9], [0.0, 0.0]];
    let posterior = |unit: f64| {
        let scale_inv: Vec<f64> = identity(2).iter().map(|v| v * unit * unit).collect();
        let model = MultivariateT::<f32>::new(3.0, 1.0, &[0.0, 0.0], &scale_inv).unwrap();
        let mut detector =
            OnlineDetector::new(ConstantHazard::new(20.0).unwrap(), model, None).unwrap();
        for row in rows {
            detector.update(&row.map(|v| v * unit)).unwrap();
        }
        detector.run_length_posterior().to_vec()
    };
    let expected = posterior(1.0);
    for unit in [1e-23, 1e19] {
        let got = posterior(unit);
        let difference = expected
            .iter()
            .zip(&got)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0, f64::max);
        check(&format!("unit {unit:e} against unit 1"), difference, 1e-5);
    }
}

/// A preallocation that cannot succeed is an error and not an abort.
#[test]
fn a_reserve_that_does_not_fit_is_an_error() {
    let mut model = MultivariateT::<f32>::new(3.0, 1.0, &[0.0, 0.0], &identity(2)).unwrap();
    assert!(matches!(
        model.reserve(usize::MAX / 2),
        Err(Error::OutOfMemory { .. })
    ));
    assert_eq!(model.run_lengths(), 1);
}
