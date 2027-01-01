//! `viterbi_changepoints`: the most probable sequence of run lengths against
//! an enumeration of every segmentation with closed-form segment marginals,
//! and its contract.

use bcpd::{
    online_changepoint_detection, viterbi_changepoints, viterbi_changepoints_with, ConstantHazard,
    Error, Hazard, Likelihood, MapRunLengths, MultivariateT, NormalKnownVariance, Poisson, Real,
    Rejection, StudentT,
};

use crate::fixture::{check, Fixture};

/// The log probability of the path against the enumeration, relative to
/// the value. Measured: 2.5e-15.
const LOG_PROBABILITY_F64: f64 = 1e-12;
/// Measured: 9.8e-8.
const LOG_PROBABILITY_F32: f64 = 5e-6;

const HAZARDS: [&str; 3] = ["constant", "varying", "frequent"];

/// The hazard of a fixture, as in `make_fixtures.py`, as a table.
fn hazard(label: &str, observations: usize) -> Vec<f64> {
    (0..observations)
        .map(|r| match label {
            "constant" => 0.25,
            "varying" => 1.0 / (r as f64 + 2.0),
            "frequent" => 0.75,
            other => panic!("no hazard {other}"),
        })
        .collect()
}

/// Asserts the path of the enumeration, and returns the relative difference
/// of the log probability.
fn enumeration_error<'a, T, L>(
    fixture: &Fixture,
    label: &str,
    data: impl IntoIterator<Item = &'a L::Observation, IntoIter: ExactSizeIterator + Clone>,
    likelihood: L,
) -> f64
where
    T: Real,
    L: Likelihood<T>,
    L::Observation: 'a,
{
    let expected = fixture.indices("run_lengths");
    let table = hazard(label, expected.len() - 1);
    let path = viterbi_changepoints(data, table.as_slice(), likelihood).unwrap();
    assert_eq!(path.run_lengths(), expected, "{}", fixture.name());
    let log_probability = fixture.scalar("log_probability");
    ((path.log_probability() - log_probability) / log_probability).abs()
}

fn normal<T: Real>(fixture: &Fixture) -> NormalKnownVariance<T> {
    NormalKnownVariance::new(
        fixture.scalar("variance"),
        fixture.scalar("mu"),
        fixture.scalar("prior_variance"),
    )
    .unwrap()
}

fn poisson<T: Real>(fixture: &Fixture) -> Poisson<T> {
    Poisson::new(fixture.scalar("alpha"), fixture.scalar("beta")).unwrap()
}

fn multivariate_t<T: Real>(fixture: &Fixture) -> MultivariateT<T> {
    MultivariateT::new(
        fixture.scalar("dof"),
        fixture.scalar("kappa"),
        fixture.values("mu"),
        fixture.values("scale_inv"),
    )
    .unwrap()
}

#[test]
fn the_path_is_the_best_of_all_segmentations() {
    let (mut wide, mut narrow) = (0.0_f64, 0.0_f64);
    for label in HAZARDS {
        let load = |model: &str| Fixture::load(&format!("math_viterbi_{model}_{label}"));

        let fixture = load("student_t");
        let data = fixture.values("data");
        wide = wide.max(enumeration_error(
            &fixture,
            label,
            data,
            fixture.student_t::<f64>(),
        ));
        narrow = narrow.max(enumeration_error(
            &fixture,
            label,
            data,
            fixture.student_t::<f32>(),
        ));

        let fixture = load("normal");
        let data = fixture.values("data");
        wide = wide.max(enumeration_error(
            &fixture,
            label,
            data,
            normal::<f64>(&fixture),
        ));
        narrow = narrow.max(enumeration_error(
            &fixture,
            label,
            data,
            normal::<f32>(&fixture),
        ));

        let fixture = load("poisson");
        let data = fixture.values("data");
        wide = wide.max(enumeration_error(
            &fixture,
            label,
            data,
            poisson::<f64>(&fixture),
        ));
        narrow = narrow.max(enumeration_error(
            &fixture,
            label,
            data,
            poisson::<f32>(&fixture),
        ));

        let fixture = load("mv");
        let rows = || fixture.values("data").chunks_exact(2);
        wide = wide.max(enumeration_error(
            &fixture,
            label,
            rows(),
            multivariate_t::<f64>(&fixture),
        ));
        narrow = narrow.max(enumeration_error(
            &fixture,
            label,
            rows(),
            multivariate_t::<f32>(&fixture),
        ));
    }
    check("log probability f64", wide, LOG_PROBABILITY_F64);
    check("log probability f32", narrow, LOG_PROBABILITY_F32);
}

fn series() -> Vec<f64> {
    Fixture::load("numpy_unbounded").values("data").to_vec()
}

fn prior() -> StudentT<f64> {
    StudentT::new(0.1, 0.01, 1.0, 0.0).unwrap()
}

fn run(data: &[f64], lam: f64) -> MapRunLengths {
    viterbi_changepoints(data, ConstantHazard::new(lam).unwrap(), prior()).unwrap()
}

#[test]
fn every_step_grows_the_run_or_ends_it() {
    let data = series();
    let path = run(&data, 40.0);
    let run_lengths = path.run_lengths();
    assert_eq!(run_lengths.len(), data.len() + 1);
    assert_eq!(run_lengths[0], 0);
    for t in 1..run_lengths.len() {
        assert!(run_lengths[t] == 0 || run_lengths[t] == run_lengths[t - 1] + 1);
    }
    let changepoints = path.changepoints();
    assert!(!changepoints.is_empty());
    assert!(changepoints.iter().all(|&t| run_lengths[t] == 0));
    assert_eq!(
        changepoints.len(),
        run_lengths[1..].iter().filter(|&&r| r == 0).count()
    );
}

#[test]
fn the_path_agrees_with_the_map_run_lengths_on_a_clear_change() {
    // The series of the crate example: 8 points near 0 and 8 near 5.
    let mut data = vec![0.1, -0.2, 0.0, 0.3, -0.1, 0.2, -0.3, 0.1];
    data.extend([5.1, 4.8, 5.0, 5.3, 4.9, 5.2, 4.7, 5.1]);
    let path = run(&data, 100.0);
    assert_eq!(path.changepoints(), [8]);
    let forward =
        online_changepoint_detection(&data, ConstantHazard::new(100.0).unwrap(), prior(), None)
            .unwrap();
    assert_eq!(
        path.run_lengths()[data.len()],
        forward.map_run_lengths()[data.len()]
    );
}

#[test]
fn the_extreme_hazards_give_the_degenerate_paths() {
    let data = &series()[..12];
    // lam = 1: a changepoint after every observation.
    let always = run(data, 1.0);
    assert_eq!(always.run_lengths(), [0; 13]);
    assert_eq!(always.changepoints(), (1..=12).collect::<Vec<_>>());
    // lam = inf: none.
    let never = run(data, f64::INFINITY);
    assert_eq!(never.run_lengths(), (0..=12).collect::<Vec<_>>());
    assert!(never.changepoints().is_empty());
}

/// With `H = 1/2` the end of a run and its growth have the same
/// probability, so the best path into run length 0 ties with the growth of
/// its origin. The smallest run length wins, as `torch.argmax` decides in
/// the Python function, and the path ends with a changepoint.
#[test]
fn a_tie_goes_to_the_smallest_run_length() {
    let data = &series()[..12];
    let path = run(data, 2.0);
    assert_eq!(path.run_lengths()[12], 0);
    assert_eq!(path.changepoints().last(), Some(&12));
    // Without the tie the same series ends its path with its longest run.
    let path = run(data, 2.5);
    assert_ne!(path.run_lengths()[12], 0);
}

/// A model under which every observation has density 1 at every run length.
struct Flat {
    run_lengths: usize,
    /// The log density at the run lengths from 2.
    beyond: f64,
}

impl Likelihood<f64> for Flat {
    type Observation = f64;

    fn check(&self, _x: &f64) -> Result<(), Rejection> {
        Ok(())
    }

    fn reserve(&mut self, _run_lengths: usize) -> Result<(), Error> {
        Ok(())
    }

    fn run_lengths(&self) -> usize {
        self.run_lengths
    }

    fn log_predictive(&self, _x: &f64, out: &mut [f64]) {
        out.fill(0.0);
        if let Some(rest) = out.get_mut(2..) {
            rest.fill(self.beyond);
        }
    }

    fn absorb(&mut self, _x: &f64, limit: usize) {
        self.run_lengths = (self.run_lengths + 1).min(limit);
    }
}

/// With that model and `H = 1/2` every path has the same probability, so
/// every maximum is a tie between all the run lengths. The Python function
/// returns this path for the same model (`tests/test_rust_viterbi.py`).
#[test]
fn equal_paths_go_to_a_changepoint_after_every_observation() {
    let flat = Flat {
        run_lengths: 1,
        beyond: 0.0,
    };
    let path = viterbi_changepoints(&[0.0; 6], ConstantHazard::new(2.0).unwrap(), flat).unwrap();
    assert_eq!(path.run_lengths(), [0; 7]);
    assert_eq!(path.log_probability(), 6.0 * 0.5_f64.ln());
}

/// A run of length 1 always ends here, so no path reaches a run length
/// from 2, and the densities there take no part: subtracting the largest
/// of them would leave no finite score.
#[test]
fn a_run_length_that_no_path_reaches_does_not_set_the_scale() {
    let flat = Flat {
        run_lengths: 1,
        beyond: f64::MAX,
    };
    let hazard = [0.5, 1.0, 1.0, 1.0];
    let path = viterbi_changepoints(&[0.0; 4], hazard.as_slice(), flat).unwrap();
    assert_eq!(path.run_lengths(), [0, 1, 0, 1, 0]);
    assert_eq!(path.log_probability(), 2.0 * 0.5_f64.ln());
}

#[test]
fn a_table_and_a_constant_hazard_give_the_same_path() {
    let data = series();
    let table = vec![1.0 / 40.0; data.len()];
    let from_table = viterbi_changepoints(&data, table.as_slice(), prior()).unwrap();
    assert_eq!(from_table, run(&data, 40.0));
}

/// The posterior mean of a run reaches the data slowly, so the best log
/// density of each of the first observations is between `-1e19` and
/// `-1e15`. Added to the scores, those terms would hide the logarithm of
/// the hazard, and the growth of a run would tie with its end.
#[test]
fn data_far_from_the_prior_mean_keep_the_hazard() {
    let data: Vec<f64> = series().iter().map(|x| x + 1e10).collect();
    let model = || NormalKnownVariance::<f64>::new(1.0, 0.0, 4.0).unwrap();
    let path = viterbi_changepoints(&data, ConstantHazard::new(50.0).unwrap(), model()).unwrap();
    // A new segment would start from the prior again, so there is none.
    assert_eq!(path.run_lengths(), (0..=data.len()).collect::<Vec<_>>());
    assert!(path.log_probability() < -1e19);
}

struct Bad(f64);

impl Hazard for Bad {
    fn probability(&self, run_length: usize) -> f64 {
        if run_length == 3 {
            self.0
        } else {
            0.1
        }
    }
}

#[test]
fn the_errors() {
    let data = series();
    let hazard = || ConstantHazard::new(40.0).unwrap();
    let empty: &[f64] = &[];
    assert_eq!(
        viterbi_changepoints(empty, hazard(), prior()),
        Err(Error::EmptyData)
    );

    let mut used = prior();
    used.absorb(&0.5, usize::MAX);
    assert_eq!(
        viterbi_changepoints(&data, hazard(), used),
        Err(Error::UsedLikelihood)
    );

    let mut with_nan = data.clone();
    with_nan[5] = f64::NAN;
    assert_eq!(
        viterbi_changepoints(&with_nan, hazard(), prior()),
        Err(Error::NonFiniteObservation { index: 5 })
    );

    // The series reads the run lengths below its length.
    let short = vec![0.1; data.len() - 1];
    assert_eq!(
        viterbi_changepoints(&data, short.as_slice(), prior()),
        Err(Error::HazardUndefined {
            run_length: data.len() - 1
        })
    );
    for value in [1.5, -0.1, f64::NAN] {
        match viterbi_changepoints(&data, Bad(value), prior()) {
            Err(Error::HazardOutOfRange { run_length: 3, .. }) => {}
            other => panic!("hazard {value}: {other:?}"),
        }
    }
    // Run length 3 is not read by a series of 3 observations.
    assert!(viterbi_changepoints(&data[..3], Bad(1.5), prior()).is_ok());

    let mut calls = 0;
    let stopped = viterbi_changepoints_with(&data, hazard(), prior(), &mut || {
        calls += 1;
        calls == 4
    });
    assert_eq!(stopped, Err(Error::Interrupted));
}

/// The squared distance of `1e30` to the mean overflows `f32`, so every
/// density of that observation is `-inf`.
#[test]
fn an_observation_that_no_run_length_can_score_is_an_error() {
    let data = [0.0, 1.0, 1e30, 0.5];
    let hazard = ConstantHazard::new(50.0).unwrap();
    let narrow = StudentT::<f32>::new(0.1, 0.1, 1.0, 0.0).unwrap();
    assert_eq!(
        viterbi_changepoints(&data, hazard, narrow),
        Err(Error::DegeneratePosterior { index: 2 })
    );
    let wide = StudentT::<f64>::new(0.1, 0.1, 1.0, 0.0).unwrap();
    assert!(viterbi_changepoints(&data, hazard, wide).is_ok());
}
