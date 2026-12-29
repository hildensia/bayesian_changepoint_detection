//! Pins agreement with the Torch backend: `online_changepoint_detection`
//! and `OnlineChangepointDetector`, with and without `max_run_length`.
//!
//! The Torch state is float32, so its rounding sets the tolerance. Each
//! fixture also holds a float64 recursion on the same series (`f64.`
//! keys), which the crate is compared with in both precisions.

use bcp_core::{map_changepoints, ConstantHazard, OnlineDetector, Real, RunLengthPosterior};

use crate::fixture::{check, Fixture};

/// Series on which the Torch detectors work.
const SERIES: [&str; 6] = [
    "torch_benchmark_250",
    "torch_benchmark_1000",
    "torch_benchmark_streaming",
    "torch_offset_1e10",
    "torch_length_1",
    "torch_constant",
];

/// Largest absolute difference of a posterior probability from Torch, with
/// the crate in either precision. Torch's float32 rounding sets it.
/// Measured: 6.6e-6 with `f32` state, 3.9e-6 with `f64` state.
const AGAINST_TORCH: f64 = 1e-4;
/// The crate with `f64` state against the float64 recursion.
/// Measured: 2.9e-14.
const F64_AGAINST_F64: f64 = 1e-10;
/// The crate with `f32` state against the float64 recursion.
/// Measured: 4.9e-6.
const F32_AGAINST_F64: f64 = 1e-4;

fn bound(fixture: &Fixture) -> Option<usize> {
    Some(fixture.scalar("max_run_length") as usize)
}

fn against_torch<T: Real>(name: &str, precision: &str) {
    let fixture = Fixture::load(name);
    // The Torch streaming class and the Torch batch function agree bit for
    // bit, so one comparison covers both.
    assert_eq!(fixture.scalar("streaming_equals_batch"), 1.0);

    let result: RunLengthPosterior<T> = fixture.run(None);
    check(
        &format!("{name} {precision} against Torch"),
        fixture.column_error(&result, ""),
        AGAINST_TORCH,
    );
    assert_eq!(fixture.map_mismatches(&result, ""), 0, "{name} {precision}");
    for separation in [0, 5] {
        let expected = fixture.indices(&format!("map_changepoints.{separation}"));
        assert_eq!(
            map_changepoints(result.map_run_lengths(), separation),
            expected,
            "{name} {precision}: MAP changepoints, min_separation {separation}"
        );
    }

    let bounded: RunLengthPosterior<T> = fixture.run(bound(&fixture));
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
}

#[test]
fn f32_matches_torch() {
    for name in SERIES {
        against_torch::<f32>(name, "f32");
    }
}

#[test]
fn f64_matches_torch() {
    for name in SERIES {
        against_torch::<f64>(name, "f64");
    }
}

#[test]
fn both_precisions_match_the_float64_recursion() {
    for name in SERIES {
        let fixture = Fixture::load(name);
        check(
            &format!("{name} f64 against float64"),
            fixture.column_error(&fixture.run::<f64>(None), "f64."),
            F64_AGAINST_F64,
        );
        check(
            &format!("{name} f64 bounded against float64"),
            fixture.column_error(&fixture.run::<f64>(bound(&fixture)), "f64.bounded."),
            F64_AGAINST_F64,
        );
        check(
            &format!("{name} f32 against float64"),
            fixture.column_error(&fixture.run::<f32>(None), "f64."),
            F32_AGAINST_F64,
        );
        check(
            &format!("{name} f32 bounded against float64"),
            fixture.column_error(&fixture.run::<f32>(bound(&fixture)), "f64.bounded."),
            F32_AGAINST_F64,
        );
    }
}

/// A predictive density below the float32 range for every run length (the
/// failure that upstream PR #130 describes). The fixture pins what Torch
/// does: the column after the jump at index 40 is all zeros, and so is
/// every later one. The crate must give the float64 posterior instead.
#[test]
fn predictive_underflow_keeps_the_posterior() {
    let fixture = Fixture::load("torch_underflow");
    for t in fixture.indices("columns") {
        let torch_mass: f64 = fixture.values(&format!("col.{t}")).iter().sum();
        if t <= 40 {
            assert!((torch_mass - 1.0).abs() < 1e-5, "Torch column {t}");
        } else {
            assert_eq!(torch_mass, 0.0, "Torch column {t} is no longer all zeros");
        }
    }
    assert_eq!(fixture.indices("map_changepoints.0").len(), 40);

    fn crate_side<T: Real>(fixture: &Fixture, precision: &str, tolerance: f64) {
        let result: RunLengthPosterior<T> = fixture.run(None);
        check(
            &format!("underflow {precision} against float64"),
            fixture.column_error(&result, "f64."),
            tolerance,
        );
        assert_eq!(fixture.map_mismatches(&result, "f64."), 0);
        assert_eq!(map_changepoints(result.map_run_lengths(), 0), vec![40]);
        let bounded: RunLengthPosterior<T> = fixture.run(bound(fixture));
        check(
            &format!("underflow {precision} bounded against float64"),
            fixture.column_error(&bounded, "f64.bounded."),
            tolerance,
        );

        // The state is finite at every step, and every column has mass 1.
        let hazard = ConstantHazard::new(fixture.scalar("lam")).unwrap();
        let mut detector = OnlineDetector::new(hazard, fixture.student_t::<T>(), None).unwrap();
        for x in fixture.values("data") {
            let mass: f64 = detector.update(x).unwrap().iter().map(|p| p.to_f64()).sum();
            assert!((mass - 1.0).abs() < 1e-6, "{precision}: mass {mass}");
            assert!(detector
                .log_run_length_posterior()
                .iter()
                .all(|v| v.is_finite()));
        }
    }
    crate_side::<f64>(&fixture, "f64", F64_AGAINST_F64);
    // Measured: 2.9e-5, with the bound. Dropping run lengths above the bound
    // and renormalizing divides by a small retained mass on this series.
    crate_side::<f32>(&fixture, "f32", 5e-4);
}
