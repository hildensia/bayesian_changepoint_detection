//! The semantics and error cases of the Python API that the crate keeps.
//! These pin behavior and are not proofs of the mathematics.

use bcpd::{
    map_changepoints, online_changepoint_detection, ConstantHazard, Error, Hazard, OnlineDetector,
    RunLengthPosterior, StudentT,
};

use crate::fixture::{check, Fixture};

fn series() -> Vec<f64> {
    Fixture::load("numpy_unbounded").values("data").to_vec()
}

fn prior() -> StudentT<f64> {
    StudentT::new(0.1, 0.01, 1.0, 0.0).unwrap()
}

fn run(data: &[f64], lam: f64, bound: Option<usize>) -> RunLengthPosterior<f64> {
    online_changepoint_detection(data, ConstantHazard::new(lam).unwrap(), prior(), bound).unwrap()
}

#[test]
fn constant_hazard_rejects_what_python_rejects() {
    for lam in [0.5, 0.0, -3.0, f64::NAN, f64::NEG_INFINITY] {
        match ConstantHazard::new(lam) {
            Err(Error::InvalidHazardRate { .. }) => {}
            other => panic!("lam = {lam}: {other:?}"),
        }
    }
    assert_eq!(ConstantHazard::new(1.0).unwrap().probability(7), 1.0);
    assert_eq!(
        ConstantHazard::new(250.0).unwrap().probability(0),
        1.0 / 250.0
    );
    assert_eq!(
        ConstantHazard::new(f64::INFINITY).unwrap().probability(3),
        0.0
    );
}

#[test]
fn column_zero_is_the_prior_and_run_length_zero_is_the_hazard() {
    let data = series();
    let wide = run(&data, 40.0, None);
    assert_eq!(wide.column(0), [1.0]);
    let worst = (1..=data.len())
        .map(|t| (wide.probability(0, t) - 1.0 / 40.0).abs())
        .fold(0.0, f64::max);
    // Measured: 2.1e-17.
    check("R[0, t] against the hazard, f64", worst, 1e-15);

    let narrow: RunLengthPosterior<f32> = online_changepoint_detection(
        &data,
        ConstantHazard::new(40.0).unwrap(),
        StudentT::new(0.1, 0.01, 1.0, 0.0).unwrap(),
        None,
    )
    .unwrap();
    let worst = (1..=data.len())
        .map(|t| (f64::from(narrow.probability(0, t)) - 1.0 / 40.0).abs())
        .fold(0.0, f64::max);
    // Measured: 1.2e-8.
    check("R[0, t] against the hazard, f32", worst, 1e-7);
}

#[test]
fn every_column_has_mass_one() {
    let data = series();
    for bound in [None, Some(7)] {
        let result = run(&data, 40.0, bound);
        for t in 0..=data.len() {
            let column = result.column(t);
            let expected = bound.map_or(t, |k| t.min(k)) + 1;
            assert_eq!(column.len(), expected);
            assert!((column.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn the_extreme_hazards_give_the_degenerate_posteriors() {
    let data = &series()[..12];
    // lam = 1: a changepoint before every observation.
    let always = run(data, 1.0, None);
    // lam = inf: none, the run length is the number of observations.
    let never = run(data, f64::INFINITY, None);
    for t in 1..=data.len() {
        assert_eq!(always.probability(0, t), 1.0);
        assert_eq!(always.map_run_lengths()[t], 0);
        assert_eq!(never.probability(t, t), 1.0);
        assert_eq!(never.map_run_lengths()[t], t);
    }
}

#[test]
fn batch_and_streaming_are_the_same_kernel() {
    let data = series();
    for bound in [None, Some(20)] {
        let batch = run(&data, 40.0, bound);
        let mut detector =
            OnlineDetector::new(ConstantHazard::new(40.0).unwrap(), prior(), bound).unwrap();
        assert_eq!(detector.run_length_posterior(), batch.column(0));
        for (t, x) in data.iter().enumerate() {
            let posterior = detector.update(x).unwrap().to_vec();
            assert_eq!(posterior, batch.column(t + 1));
            assert_eq!(detector.observations(), t + 1);
            assert_eq!(detector.map_run_length(), batch.map_run_lengths()[t + 1]);
            let lag = posterior.len() - 1;
            assert_eq!(detector.changepoint_probability(lag), Ok(posterior[lag]));
            assert_eq!(
                detector.changepoint_probability(lag + 1),
                Err(Error::LagOutOfRange {
                    lag: lag + 1,
                    max: lag
                })
            );
        }
    }
}

#[test]
fn the_dense_matrix_and_the_lagged_probabilities_follow_r() {
    let data = &series()[..30];
    let result = run(data, 40.0, None);
    let side = data.len() + 1;
    let dense = result.to_dense();
    assert_eq!(dense.len(), side * side);
    for r in 0..side {
        for t in 0..side {
            let expected = if r <= t { result.column(t)[r] } else { 0.0 };
            assert_eq!(dense[r * side + t], expected);
        }
    }
    // changepoint_probabilities(R, lag)[tau] == R[lag, tau + lag].
    let lagged = result.changepoint_probabilities(10).unwrap();
    assert_eq!(lagged.len(), side - 10);
    for (tau, &p) in lagged.iter().enumerate() {
        assert_eq!(p, dense[10 * side + tau + 10]);
    }
    assert_eq!(result.changepoint_probabilities(30).unwrap().len(), 1);
    assert_eq!(
        result.changepoint_probabilities(31),
        Err(Error::LagOutOfRange { lag: 31, max: 30 })
    );
}

#[test]
fn map_changepoints_follows_get_map_changepoints() {
    // Implied starts 0 0 0 3 3 5 5 4 5: forward moves to 3, 5 and 5 again.
    let run_lengths = [0, 1, 2, 0, 1, 0, 1, 3, 3];
    assert_eq!(map_changepoints(&run_lengths, 0), vec![3, 5]);
    assert_eq!(map_changepoints(&run_lengths, 2), vec![3, 5]);
    assert_eq!(map_changepoints(&run_lengths, 3), vec![3]);
    // Index 0 is never reported, and a start that moves back is not one.
    assert_eq!(map_changepoints(&[0, 1, 2, 3], 0), Vec::<usize>::new());
    assert_eq!(map_changepoints(&[0, 0, 2, 3], 0), vec![1]);
    assert_eq!(map_changepoints(&[0], 0), Vec::<usize>::new());
}

#[test]
fn invalid_arguments_are_rejected() {
    let hazard = ConstantHazard::new(40.0).unwrap();
    for value in [0, usize::MAX] {
        assert_eq!(
            OnlineDetector::new(hazard, prior(), Some(value)).err(),
            Some(Error::InvalidMaxRunLength { value })
        );
        assert_eq!(
            online_changepoint_detection::<f64, _, _>(&[0.0], hazard, prior(), Some(value)).err(),
            Some(Error::InvalidMaxRunLength { value })
        );
    }
    // A beta that is positive in f64 and rounds to 0 in f32.
    assert!(StudentT::<f64>::new(0.1, 1e-46, 1.0, 0.0).is_ok());
    assert!(matches!(
        StudentT::<f32>::new(0.1, 1e-46, 1.0, 0.0),
        Err(Error::InvalidPrior { name: "beta", .. })
    ));
    assert_eq!(
        online_changepoint_detection::<f64, _, _>(&[], hazard, prior(), None).err(),
        Some(Error::EmptyData)
    );
    assert_eq!(
        online_changepoint_detection::<f64, _, _>(&[0.0, 1.0, f64::NAN], hazard, prior(), None)
            .err(),
        Some(Error::NonFiniteObservation { index: 2 })
    );
    for (alpha, beta, kappa, mu, name) in [
        (0.0, 1.0, 1.0, 0.0, "alpha"),
        (1.0, -1.0, 1.0, 0.0, "beta"),
        (1.0, 1.0, f64::NAN, 0.0, "kappa"),
        (1.0, 1.0, 1.0, f64::INFINITY, "mu"),
    ] {
        match StudentT::<f64>::new(alpha, beta, kappa, mu) {
            Err(Error::InvalidPrior { name: rejected, .. }) => assert_eq!(rejected, name),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn a_used_likelihood_is_rejected() {
    let hazard = ConstantHazard::new(40.0).unwrap();
    let mut detector = OnlineDetector::new(hazard, prior(), None).unwrap();
    detector.update(&0.3).unwrap();
    let used = detector.likelihood().clone();
    assert_eq!(
        OnlineDetector::new(hazard, used, None).err(),
        Some(Error::UsedLikelihood)
    );
}

#[test]
fn a_bound_at_or_above_the_series_length_is_no_bound() {
    // It also allocates for the series, not for the bound.
    let data = &series()[..12];
    let exact = run(data, 40.0, None);
    assert_eq!(run(data, 40.0, Some(12)), exact);
    assert_eq!(run(data, 40.0, Some(usize::MAX - 1)), exact);
    assert_ne!(run(data, 40.0, Some(11)), exact);
}

#[test]
fn a_bound_larger_than_memory_streams_like_no_bound() {
    let hazard = ConstantHazard::new(40.0).unwrap();
    let mut bounded = OnlineDetector::new(hazard, prior(), Some(usize::MAX - 1)).unwrap();
    let mut exact = OnlineDetector::new(hazard, prior(), None).unwrap();
    for x in &series() {
        assert_eq!(bounded.update(x).unwrap(), exact.update(x).unwrap());
    }
}

#[test]
fn a_lag_above_the_bound_is_an_error_and_not_zeros() {
    let result = run(&series()[..10], 40.0, Some(3));
    assert_eq!(result.changepoint_probabilities(3).unwrap().len(), 8);
    assert_eq!(
        result.changepoint_probabilities(5),
        Err(Error::LagOutOfRange { lag: 5, max: 3 })
    );
}

/// A hazard that is a probability up to run length 2 only.
struct Broken;

impl Hazard for Broken {
    fn probability(&self, run_length: usize) -> f64 {
        if run_length < 3 {
            0.1
        } else {
            1.5
        }
    }
}

#[test]
fn a_hazard_outside_the_unit_interval_is_rejected() {
    let expected = Error::HazardOutOfRange {
        run_length: 3,
        value: 1.5,
    };
    // With a bound the whole table is checked at construction.
    assert_eq!(
        OnlineDetector::new(Broken, prior(), Some(5)).err(),
        Some(expected.clone())
    );
    // Without one, when the run length is first reached.
    let mut detector = OnlineDetector::new(Broken, prior(), None).unwrap();
    for x in [0.1, 0.2, 0.3] {
        detector.update(&x).unwrap();
    }
    let before = detector.run_length_posterior().to_vec();
    assert_eq!(detector.update(&0.4).err(), Some(expected.clone()));
    assert_eq!(detector.run_length_posterior(), before);
    assert_eq!(detector.observations(), 3);
    // Three observations read H(0), H(1) and H(2) only, in the batch
    // function as in the stream. A fourth reads H(3).
    assert!(
        online_changepoint_detection::<f64, _, _>(&[0.1, 0.2, 0.3], Broken, prior(), None).is_ok()
    );
    assert_eq!(
        online_changepoint_detection::<f64, _, _>(&[0.1, 0.2, 0.3, 0.4], Broken, prior(), None)
            .err(),
        Some(expected)
    );
}

#[test]
fn a_table_of_one_value_is_the_constant_hazard() {
    let data = series();
    for bound in [None, Some(20)] {
        let table = vec![1.0 / 40.0; data.len()];
        let from_table =
            online_changepoint_detection::<f64, _, _>(&data, table, prior(), bound).unwrap();
        let constant = run(&data, 40.0, bound);
        for t in 0..=data.len() {
            assert_eq!(from_table.column(t), constant.column(t));
        }
    }
}

#[test]
fn a_table_that_ends_too_early_is_reported_and_can_grow() {
    let data = series();
    let full: Vec<f64> = (0..data.len()).map(|r| 1.0 / (r as f64 + 2.0)).collect();
    // A series of n observations reads n values.
    let short = &full[..data.len() - 1];
    assert_eq!(
        online_changepoint_detection::<f64, _, _>(&data, short, prior(), None).err(),
        Some(Error::HazardUndefined {
            run_length: data.len() - 1
        })
    );
    // With a bound of 20 it reads 21, and `new` reads only the ones it has.
    let expected =
        online_changepoint_detection::<f64, _, _>(&data, full.as_slice(), prior(), Some(20))
            .unwrap();
    let mut detector = OnlineDetector::new(full[..3].to_vec(), prior(), Some(20)).unwrap();
    for x in &data[..3] {
        detector.update(x).unwrap();
    }
    let before = detector.run_length_posterior().to_vec();
    assert_eq!(
        detector.update(&data[3]).err(),
        Some(Error::HazardUndefined { run_length: 3 })
    );
    assert_eq!(detector.run_length_posterior(), before);
    assert_eq!(detector.observations(), 3);
    detector.hazard_mut().extend_from_slice(&full[3..21]);
    for (t, x) in data.iter().enumerate().skip(3) {
        assert_eq!(detector.update(x).unwrap(), expected.column(t + 1));
    }
    // A value outside [0, 1] is rejected when the detector first reads it.
    assert_eq!(
        online_changepoint_detection::<f64, _, _>(&data[..2], &[0.5, 1.5][..], prior(), None).err(),
        Some(Error::HazardOutOfRange {
            run_length: 1,
            value: 1.5
        })
    );
    let nan = online_changepoint_detection::<f64, _, _>(&data[..1], &[f64::NAN][..], prior(), None);
    assert!(matches!(
        nan.err(),
        Some(Error::HazardOutOfRange { run_length: 0, .. })
    ));
}

#[test]
fn a_rejected_observation_leaves_the_detector_as_it_was() {
    let data = series();
    let hazard = ConstantHazard::new(40.0).unwrap();
    let mut clean = OnlineDetector::new(hazard, prior(), Some(20)).unwrap();
    let mut probed = OnlineDetector::new(hazard, prior(), Some(20)).unwrap();
    // Before the first observation too: the shift is not set by a reject.
    for (t, x) in data.iter().enumerate() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                probed.update(&bad).err(),
                Some(Error::NonFiniteObservation { index: t })
            );
        }
        assert_eq!(probed.update(x).unwrap(), clean.update(x).unwrap());
    }
}

#[test]
fn an_overflow_in_f32_is_an_error_and_not_a_nan() {
    // The squared residual of 1e30 overflows float32, so no run length has
    // a finite density. In float64 the same series is fine.
    let hazard = ConstantHazard::new(40.0).unwrap();
    let narrow = StudentT::<f32>::new(0.1, 0.01, 1.0, 0.0).unwrap();
    let mut detector = OnlineDetector::new(hazard, narrow, None).unwrap();
    detector.update(&0.0).unwrap();
    let before = detector.run_length_posterior().to_vec();
    assert_eq!(
        detector.update(&1e30).err(),
        Some(Error::DegeneratePosterior { index: 1 })
    );
    assert_eq!(detector.run_length_posterior(), before);
    assert_eq!(detector.update(&0.5).unwrap().len(), 3);

    let result = run(&[0.0, 1e30, 0.5], 40.0, None);
    assert!(result.column(3).iter().all(|p| p.is_finite()));
}

#[test]
fn a_shift_of_the_data_and_the_prior_mean_changes_nothing() {
    // The fixture's series is `base + 1e10` with prior mean 1e10.
    let fixture = Fixture::load("torch_offset_1e10");
    let shifted = fixture.values("data");
    let base: Vec<f64> = shifted.iter().map(|x| x - 1e10).collect();
    let hazard = ConstantHazard::new(fixture.scalar("lam")).unwrap();

    fn worst<T: bcpd::Real>(a: &RunLengthPosterior<T>, b: &RunLengthPosterior<T>) -> f64 {
        (0..=a.observations())
            .flat_map(|t| a.column(t).iter().zip(b.column(t)))
            .map(|(x, y)| (x.to_f64() - y.to_f64()).abs())
            .fold(0.0, f64::max)
    }
    let at_offset: RunLengthPosterior<f64> = fixture.run(None);
    let at_zero = online_changepoint_detection(&base, hazard, prior(), None).unwrap();
    // Measured: 0. Both runs center on their first observation, and the
    // centered series are the same floats.
    check("translation f64", worst(&at_offset, &at_zero), 1e-12);

    let at_offset: RunLengthPosterior<f32> = fixture.run(None);
    let narrow = StudentT::<f32>::new(0.1, 0.01, 1.0, 0.0).unwrap();
    let at_zero = online_changepoint_detection(&base, hazard, narrow, None).unwrap();
    // Measured: 0, for the same reason.
    check("translation f32", worst(&at_offset, &at_zero), 1e-6);
}

#[test]
fn posterior_means_are_in_the_units_of_the_data() {
    let hazard = ConstantHazard::new(40.0).unwrap();
    let model = StudentT::<f32>::new(0.1, 0.01, 1.0, 5.0).unwrap();
    let mut detector = OnlineDetector::new(hazard, model, None).unwrap();
    assert_eq!(detector.likelihood().posterior_mean(0), Some(5.0));
    assert_eq!(detector.likelihood().posterior_mean(1), None);
    detector.update(&1e6).unwrap();
    // Run length 0 is the prior, run length 1 has seen one point at 1e6.
    assert_eq!(detector.likelihood().posterior_mean(0), Some(5.0));
    let mean = detector.likelihood().posterior_mean(1).unwrap();
    assert!((mean - (5.0 + 1e6) / 2.0).abs() < 0.1, "{mean}");
}
