//! The Normal model with known variance and the Poisson model. The
//! references are `scipy.stats.norm` and `scipy.stats.nbinom` on the
//! closed-form posterior of each segment, and an enumeration of every
//! segmentation with closed-form segment marginals.

use bcp_core::{
    online_changepoint_detection, ConstantHazard, Error, Hazard, Likelihood, NormalKnownVariance,
    OnlineDetector, Poisson, Real, RunLengthPosterior,
};

use crate::fixture::{check, Fixture};

/// Log predictive densities against `scipy.stats.norm`. Measured: 7.8e-16.
const NORMAL_PREDICTIVE_F64: f64 = 1e-11;
/// Measured: 2.7e-7.
const NORMAL_PREDICTIVE_F32: f64 = 5e-5;
/// Log predictive probabilities against `scipy.stats.nbinom`, relative to
/// the larger of 1 and the value. Measured: 3.3e-11 at counts near 5e4,
/// where the terms of the density are near 5e5, and 5.5e-14 at counts up to
/// 30.
const POISSON_PREDICTIVE_F64: f64 = 1e-9;
/// The `f64` density rounded to `f32`. Measured: 5.7e-8.
const POISSON_PREDICTIVE_F32: f64 = 5e-7;
/// Posterior probabilities against the enumeration. Measured: 8.8e-15.
const ENUMERATION_F64: f64 = 1e-12;
/// Measured: 7.0e-8.
const ENUMERATION_F32: f64 = 5e-6;

fn normal<T: Real>(fixture: &Fixture) -> NormalKnownVariance<T> {
    NormalKnownVariance::new(
        fixture.scalar("variance"),
        fixture.scalar("mu"),
        fixture.scalar("prior_variance"),
    )
    .expect("a valid prior")
}

fn poisson<T: Real>(fixture: &Fixture) -> Poisson<T> {
    Poisson::new(fixture.scalar("alpha"), fixture.scalar("beta")).expect("a valid prior")
}

/// The largest difference between the log predictive of every run length at
/// every step and `logpdf.<t>`, divided by the larger of 1 and the value.
fn predictive_error<T: Real, L: Likelihood<T, Observation = f64>>(
    name: &str,
    model: impl Fn(&Fixture) -> L,
) -> f64 {
    let fixture = Fixture::load(name);
    let mut model = model(&fixture);
    let mut worst = 0.0_f64;
    for (t, x) in fixture.values("data").iter().enumerate() {
        let expected = fixture.values(&format!("logpdf.{t}"));
        assert_eq!(model.run_lengths(), expected.len());
        let mut actual = vec![T::ZERO; expected.len()];
        model.log_predictive(x, &mut actual);
        for (a, e) in actual.iter().zip(expected) {
            worst = worst.max((a.to_f64() - e).abs() / e.abs().max(1.0));
        }
        model.absorb(x, usize::MAX);
    }
    worst
}

#[test]
fn normal_log_predictive_matches_scipy() {
    for name in [
        "math_normal_predictive_odd",
        "math_normal_predictive_default",
    ] {
        check(
            &format!("{name} f64"),
            predictive_error(name, normal::<f64>),
            NORMAL_PREDICTIVE_F64,
        );
        check(
            &format!("{name} f32"),
            predictive_error(name, normal::<f32>),
            NORMAL_PREDICTIVE_F32,
        );
    }
}

#[test]
fn poisson_log_predictive_matches_scipy() {
    for name in [
        "math_poisson_predictive_odd",
        "math_poisson_predictive_middle",
        "math_poisson_predictive_large",
    ] {
        check(
            &format!("{name} f64"),
            predictive_error(name, poisson::<f64>),
            POISSON_PREDICTIVE_F64,
        );
        check(
            &format!("{name} f32"),
            predictive_error(name, poisson::<f32>),
            POISSON_PREDICTIVE_F32,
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

fn enumeration_error<T: Real, L: Likelihood<T, Observation = f64>>(
    name: &str,
    hazard: impl Hazard,
    model: impl Fn(&Fixture) -> L,
) -> f64 {
    let fixture = Fixture::load(name);
    let data = fixture.values("data");
    let result: RunLengthPosterior<T> =
        online_changepoint_detection(data, hazard, model(&fixture), None).unwrap();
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

/// Every segmentation of 9 observations, with closed-form segment marginals.
#[test]
fn posterior_matches_the_enumeration_of_all_segmentations() {
    let constant = || ConstantHazard::new(4.0).unwrap();
    let name = "math_normal_enumeration_constant";
    let varying = "math_normal_enumeration_varying";
    for (what, error, tolerance) in [
        (
            "constant hazard f64",
            enumeration_error(name, constant(), normal::<f64>),
            ENUMERATION_F64,
        ),
        (
            "constant hazard f32",
            enumeration_error(name, constant(), normal::<f32>),
            ENUMERATION_F32,
        ),
        (
            "varying hazard f64",
            enumeration_error(varying, Harmonic, normal::<f64>),
            ENUMERATION_F64,
        ),
        (
            "varying hazard f32",
            enumeration_error(varying, Harmonic, normal::<f32>),
            ENUMERATION_F32,
        ),
    ] {
        check(&format!("normal, {what}"), error, tolerance);
    }
    let name = "math_poisson_enumeration_constant";
    let varying = "math_poisson_enumeration_varying";
    for (what, error, tolerance) in [
        (
            "constant hazard f64",
            enumeration_error(name, constant(), poisson::<f64>),
            ENUMERATION_F64,
        ),
        (
            "constant hazard f32",
            enumeration_error(name, constant(), poisson::<f32>),
            ENUMERATION_F32,
        ),
        (
            "varying hazard f64",
            enumeration_error(varying, Harmonic, poisson::<f64>),
            ENUMERATION_F64,
        ),
        (
            "varying hazard f32",
            enumeration_error(varying, Harmonic, poisson::<f32>),
            ENUMERATION_F32,
        ),
    ] {
        check(&format!("poisson, {what}"), error, tolerance);
    }
}

#[test]
fn a_prior_that_is_no_distribution_is_rejected() {
    let normal = |variance, mu, prior_variance| {
        NormalKnownVariance::<f32>::new(variance, mu, prior_variance).err()
    };
    assert_eq!(normal(0.25, 3.0, 100.0), None);
    // 1e-60 and 1e60 are positive in `f64`, and the precision of the
    // predictive is outside `f32` for them.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-60, 1e60] {
        assert!(matches!(
            normal(bad, 0.0, 1.0),
            Some(Error::InvalidPrior {
                name: "variance",
                ..
            })
        ));
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e60] {
        assert!(matches!(
            normal(1.0, 0.0, bad),
            Some(Error::InvalidPrior {
                name: "prior_variance",
                ..
            })
        ));
    }
    assert_eq!(
        NormalKnownVariance::<f64>::new(1e-60, 0.0, 1e60).err(),
        None
    );
    assert!(matches!(
        normal(1.0, f64::NAN, 1.0),
        Some(Error::InvalidPrior { name: "mu", .. })
    ));

    let poisson = |alpha, beta| Poisson::<f32>::new(alpha, beta).err();
    assert_eq!(poisson(1.5, 0.4), None);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            poisson(bad, 1.0),
            Some(Error::InvalidPrior { name: "alpha", .. })
        ));
        assert!(matches!(
            poisson(1.0, bad),
            Some(Error::InvalidPrior { name: "beta", .. })
        ));
    }
}

#[test]
fn a_value_that_is_no_count_leaves_the_detector_as_it_was() {
    let hazard = ConstantHazard::new(20.0).unwrap();
    let new = || OnlineDetector::<f32, _, _>::new(hazard, Poisson::default(), Some(8)).unwrap();
    let mut detector = new();
    detector.update(&3.0).unwrap();
    detector.update(&0.0).unwrap();
    let before = detector.run_length_posterior().to_vec();
    for bad in [-1.0, 2.5, -0.5, 1e-9] {
        assert_eq!(
            detector.update(&bad).err(),
            Some(Error::NotACount { index: 2 })
        );
    }
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(
            detector.update(&bad).err(),
            Some(Error::NonFiniteObservation { index: 2 })
        );
    }
    assert_eq!(detector.observations(), 2);
    assert_eq!(detector.run_length_posterior(), before);
    assert_eq!(detector.likelihood().posterior_mean(2), Some(4.0 / 3.0));

    let mut reference = new();
    for x in [3.0, 0.0] {
        reference.update(&x).unwrap();
    }
    assert_eq!(
        detector.update(&7.0).unwrap(),
        reference.update(&7.0).unwrap()
    );

    // The batch function names the position, and -0.0 is the count 0.
    let run = |data: &[f64]| {
        online_changepoint_detection::<f32, _, _>(data, hazard, Poisson::default(), None).err()
    };
    assert_eq!(run(&[1.0, -0.0, 2.0]), None);
    assert_eq!(run(&[1.0, 0.0, 2.5]), Some(Error::NotACount { index: 2 }));
}

#[test]
fn a_used_likelihood_is_rejected() {
    let hazard = ConstantHazard::new(20.0).unwrap();
    let mut normal = NormalKnownVariance::<f32>::default();
    normal.absorb(&0.5, usize::MAX);
    assert_eq!(
        OnlineDetector::new(hazard, normal, None).err(),
        Some(Error::UsedLikelihood)
    );
    let mut poisson = Poisson::<f32>::default();
    poisson.absorb(&2.0, usize::MAX);
    assert_eq!(
        OnlineDetector::new(hazard, poisson, None).err(),
        Some(Error::UsedLikelihood)
    );
}

/// The model is translation-equivariant, and the means are kept relative to
/// the first observation: at an offset of 1e10 the `f32` state gives the
/// posterior of the same series at 0.
#[test]
fn normal_posterior_does_not_depend_on_the_offset() {
    let fixture = Fixture::load("math_normal_predictive_odd");
    let hazard = ConstantHazard::new(4.0).unwrap();
    let run = |offset: f64| {
        let data: Vec<f64> = fixture.values("data").iter().map(|x| x + offset).collect();
        let model = NormalKnownVariance::<f32>::new(0.7, -0.4 + offset, 2.5).unwrap();
        let mut detector = OnlineDetector::new(hazard, model, None).unwrap();
        for x in &data {
            detector.update(x).unwrap();
        }
        let mean = detector.likelihood().posterior_mean(data.len()).unwrap();
        (detector.run_length_posterior().to_vec(), mean - offset)
    };
    let (at_zero, mean_at_zero) = run(0.0);
    let (far, mean_far) = run(1e10);
    let worst = at_zero
        .iter()
        .zip(&far)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max);
    // Measured: 3.0e-8 and 2.1e-8. Floats near 1e10 are 1.9e-6 apart.
    check("posterior at an offset of 1e10", worst, 5e-5);
    check(
        "posterior mean at an offset of 1e10",
        (mean_at_zero - mean_far).abs(),
        5e-5,
    );
}
