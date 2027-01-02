//! The offline recursions of Fearnhead (2006) against their references.
//!
//! The `math_offline_*` fixtures are independent mathematics: chain-rule
//! `scipy` densities, exact rational sufficient statistics, and an
//! enumeration of all segmentations. Those with `mv` in their name are for
//! the multivariate model, and those with `normal` and `poisson` for the
//! Normal model with known variance and for the Poisson model. Those with
//! `independent` and `full` are for the two models of Xuan and Murphy, and
//! those with `columns` for a scalar model on several dimensions.
//! `torch_offline_jumps` pins agreement with the Torch backend.

use bcpd::{
    offline_changepoint_detection, offline_changepoint_detection_into,
    offline_changepoint_marginals, offline_changepoint_marginals_with, Error, LengthPrior,
    OfflineTables, PerDimension, ProductSettings, SegmentFullCovariance,
    SegmentIndependentFeatures, SegmentLikelihood, SegmentMultivariateT,
    SegmentNormalKnownVariance, SegmentPoisson, SegmentStudentT,
};

use crate::fixture::{check, Fixture};

/// Segment log marginals against the chain rule of `scipy.stats.t`, or of
/// `scipy.stats.multivariate_t` for the multivariate model. Measured:
/// 1.4e-14 and 4.3e-14. With `scipy.stats.norm` for the Normal model with
/// known variance and `scipy.stats.nbinom` for the Poisson model: 4.3e-14
/// and 2.0e-13. For the two models of Xuan and Murphy: 4.3e-14. For a
/// scalar model on 3 dimensions: 2.3e-13.
const SEGMENTS: f64 = 1e-11;
/// Segment log marginals against exact sums at offsets up to 1e10, relative
/// to the size of the value: the bound of
/// `tests/test_offline_large_offsets.py`. Measured: 3.0e-15, 5.1e-15 for
/// the multivariate model, and 4.1e-16 for the Normal model with known
/// variance. For the two models of Xuan and Murphy, which also have
/// dimensions at 1e8, -1e8 and 5 and a regime at 1e8 next to one at 0:
/// 7.4e-15. For the Student-t model and the Normal one with a regime at 1e8
/// next to one at 0: 2.4e-14.
const EXACT_RELATIVE: f64 = 1e-12;
/// Probabilities and log evidence against the enumeration, with the
/// Student-t likelihood. Measured: 3.6e-15, 7.1e-15 with the multivariate
/// one, 4.3e-15 with the Normal one and 1.1e-14 with the Poisson one.
const ENUMERATION: f64 = 1e-12;
/// Segment log marginals of the multivariate model against exact sums on a
/// regime at 1e8 next to one at 0, relative to the size of the value. A
/// segment across the two has a scatter of 1e16 in one direction and of the
/// noise in the other. Measured: 9.1e-11.
const MV_REGIMES_RELATIVE: f64 = 1e-9;
/// The multivariate model in one dimension against `SegmentStudentT`.
/// Measured: 2.1e-14.
const MV_ONE_DIMENSION: f64 = 1e-11;
/// Segment log marginals of the Poisson model against 60-digit arithmetic,
/// relative to the size of the value: the bound of
/// `tests/test_offline_large_offsets.py`. With counts near 1e10 the terms
/// of the formula are near 1e13 and the value carries their rounding.
/// Measured: 4.0e-12.
const POISSON_EXACT_RELATIVE: f64 = 1e-11;
/// The same with a prior shape of 1e6, in nats. The difference of two
/// `lgamma` values near 1.3e7, which the Python class takes, is off by up
/// to 1.9e-9 there. Measured: 9.1e-13.
const POISSON_LARGE_ALPHA: f64 = 1e-10;
/// Probabilities against the enumeration on tabulated likelihoods, relative
/// to the probability. Measured: 2.5e-14.
const TABLE_RELATIVE: f64 = 1e-10;
/// Log probabilities against the enumeration in log space, on a table with
/// entries below `exp(-745)`. Measured: 4.5e-13.
const DEEP: f64 = 1e-9;
/// Log values against the Torch backend on a series with level shifts of
/// 300 standard deviations. Measured: 1.8e-12, and each side is within
/// 1.8e-12 of exact sums in `P`. With the scatter as a difference of prefix
/// sums, as in Torch up to 1.3.1, a side was off by up to 1.6e-8 there.
const TORCH: f64 = 1e-10;

/// The sets of constants of `tests/test_offline_transition_rows.py`. With
/// the last four, a nine-point table has several blocks per row, entries
/// left out of a block, transitions below the floor, and columns that go
/// back to the sum of logarithms.
const SETTINGS: [(&str, usize, f64, f64); 6] = [
    ("default", 32, 100.0, -600.0),
    ("blocks_of_2", 2, 100.0, -600.0),
    ("narrow_blocks", 3, 4.0, -600.0),
    ("high_floor", 32, 100.0, -6.0),
    ("everything", 2, 4.0, -6.0),
    ("extreme", 4, 0.5, -1.0),
];

fn settings(block: usize, log_range: f64, log_floor: f64, margin: f64) -> ProductSettings {
    ProductSettings {
        block,
        log_range,
        log_floor,
        margin,
    }
}

/// Segment log likelihoods read from the `loglik.<a>` rows of a fixture.
struct Tabulated(Vec<Vec<f64>>);

impl Tabulated {
    fn load(fixture: &Fixture) -> Self {
        let n = fixture.scalar("observations") as usize;
        Self(
            (0..n)
                .map(|a| fixture.values(&format!("loglik.{a}")).to_vec())
                .collect(),
        )
    }
}

impl SegmentLikelihood for Tabulated {
    fn observations(&self) -> usize {
        self.0.len()
    }

    fn log_marginals(&self, start: usize, out: &mut [f64]) {
        out.copy_from_slice(&self.0[start]);
    }
}

fn student_t(fixture: &Fixture) -> SegmentStudentT {
    SegmentStudentT::new(
        fixture.values("data"),
        fixture.scalar("alpha"),
        fixture.scalar("beta"),
        fixture.scalar("kappa"),
        fixture.scalar("mu"),
    )
    .expect("a valid model")
}

fn length_prior(fixture: &Fixture) -> LengthPrior {
    LengthPrior::from_log_mass(fixture.values("log_prior")).expect("a valid prior")
}

fn detect<L: SegmentLikelihood>(
    likelihood: &L,
    prior: &LengthPrior,
    products: &ProductSettings,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = likelihood.observations();
    let mut q = vec![f64::NAN; n];
    let mut p = vec![f64::NAN; n * n];
    let mut pcp = vec![f64::NAN; (n - 1) * (n - 1)];
    offline_changepoint_detection_into(
        likelihood,
        prior,
        products,
        &mut q,
        &mut p,
        &mut pcp,
        &mut || false,
    )
    .expect("the detector runs");
    (q, p, pcp)
}

/// The largest absolute difference between a row of the model and the row
/// stored under `<key>.<start>`, divided by `scale(expected)`.
fn row_error(
    model: &impl SegmentLikelihood,
    fixture: &Fixture,
    key: &str,
    start: usize,
    scale: impl Fn(f64) -> f64,
) -> f64 {
    let expected = fixture.values(&format!("{key}.{start}"));
    let mut row = vec![0.0; expected.len()];
    model.log_marginals(start, &mut row);
    row.iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs() / scale(*e))
        .fold(0.0, f64::max)
}

#[test]
fn segment_marginals_match_the_scipy_chain_rule() {
    let fixture = Fixture::load("math_offline_segments");
    let model = student_t(&fixture);
    let worst = (0..model.observations())
        .map(|a| row_error(&model, &fixture, "loglik", a, |_| 1.0))
        .fold(0.0, f64::max);
    check("segment marginals against scipy", worst, SEGMENTS);
}

#[test]
fn segment_marginals_match_exact_sums_far_from_zero() {
    let mut worst = 0.0_f64;
    for offset in ["1e04", "1e06", "1e08", "1e10"] {
        for prior_mean in ["zero", "data"] {
            let fixture = Fixture::load(&format!("math_offline_exact_{offset}_{prior_mean}"));
            let model = student_t(&fixture);
            for start in fixture.indices("starts") {
                let error = row_error(&model, &fixture, "loglik", start, |e| e.abs().max(1.0));
                worst = worst.max(error);
            }
        }
    }
    check(
        "segment marginals against exact sums, relative",
        worst,
        EXACT_RELATIVE,
    );
}

/// The largest difference between `exp(pcp)` and the probabilities stored
/// under `pcp.<j>`, divided by `scale(expected)`. Panics unless the same
/// entries are 0.
fn table_error(fixture: &Fixture, pcp: &[f64], scale: impl Fn(f64) -> f64) -> f64 {
    let side = (pcp.len() as f64).sqrt() as usize;
    let mut worst = 0.0_f64;
    for j in 0..side {
        let expected = fixture.values(&format!("pcp.{j}"));
        for (t, (log, e)) in pcp[j * side..(j + 1) * side]
            .iter()
            .zip(expected)
            .enumerate()
        {
            assert_eq!(*log == f64::NEG_INFINITY, *e == 0.0, "entry [{j}, {t}]");
            if *e > 0.0 {
                worst = worst.max((log.exp() - e).abs() / scale(*e));
            }
        }
    }
    worst
}

/// The column sums of the probabilities stored under `pcp.<j>`.
fn expected_marginals(fixture: &Fixture, side: usize) -> Vec<f64> {
    let mut sums = vec![0.0; side];
    for j in 0..side {
        for (sum, value) in sums.iter_mut().zip(fixture.values(&format!("pcp.{j}"))) {
            *sum += value;
        }
    }
    sums
}

fn marginal_error(log_marginals: &[f64], expected: &[f64], scale: impl Fn(f64) -> f64) -> f64 {
    assert_eq!(log_marginals.len(), expected.len());
    log_marginals
        .iter()
        .zip(expected)
        .map(|(log, e)| {
            assert_eq!(*log == f64::NEG_INFINITY, *e == 0.0);
            (log.exp() - e).abs() / scale(*e).max(f64::MIN_POSITIVE)
        })
        .fold(0.0, f64::max)
}

/// The largest difference between the posterior of `model` and the
/// enumeration stored in `fixture`: the table, the log evidence, and the
/// marginals from both functions.
fn enumeration_error(fixture: &Fixture, model: &impl SegmentLikelihood) -> f64 {
    let prior = length_prior(fixture);
    let tables: OfflineTables = offline_changepoint_detection(model, &prior).unwrap();
    let side = tables.observations() - 1;
    let expected = expected_marginals(fixture, side);
    let marginals = offline_changepoint_marginals(model, &prior).unwrap();
    table_error(fixture, tables.log_changepoint(), |_| 1.0)
        .max((tables.log_evidence()[0] - fixture.scalar("log_evidence")).abs())
        .max(marginal_error(&marginals, &expected, |_| 1.0))
        .max(marginal_error(&tables.log_marginals(), &expected, |_| 1.0))
}

#[test]
fn student_t_posterior_matches_the_enumeration() {
    for name in ["const", "geometric", "negative_binomial"] {
        let fixture = Fixture::load(&format!("math_offline_enumeration_{name}"));
        let worst = enumeration_error(&fixture, &student_t(&fixture));
        check(&format!("enumeration, {name} prior"), worst, ENUMERATION);
    }
}

/// The model of a `math_offline_mv_*` fixture, whose `scale_inv` is the
/// scale matrix `Psi`.
fn multivariate_t(fixture: &Fixture) -> SegmentMultivariateT {
    SegmentMultivariateT::new(
        fixture.values("data"),
        fixture.scalar("dof"),
        fixture.scalar("kappa"),
        fixture.values("mu"),
        fixture.values("scale_inv"),
    )
    .expect("a valid model")
}

#[test]
fn multivariate_segment_marginals_match_the_scipy_chain_rule() {
    let fixture = Fixture::load("math_offline_mv_segments");
    let model = multivariate_t(&fixture);
    assert_eq!(model.dims(), 3);
    let worst = (0..model.observations())
        .map(|a| row_error(&model, &fixture, "loglik", a, |_| 1.0))
        .fold(0.0, f64::max);
    check(
        "multivariate segment marginals against scipy",
        worst,
        SEGMENTS,
    );
}

/// The largest error of the rows `starts` of a fixture, relative to the
/// size of the value.
fn exact_relative_error<L: SegmentLikelihood>(name: &str, model: fn(&Fixture) -> L) -> f64 {
    let fixture = Fixture::load(name);
    let model = model(&fixture);
    fixture
        .indices("starts")
        .into_iter()
        .map(|start| row_error(&model, &fixture, "loglik", start, |e| e.abs().max(1.0)))
        .fold(0.0, f64::max)
}

#[test]
fn multivariate_segment_marginals_match_exact_sums_far_from_zero() {
    let mut worst = 0.0_f64;
    for offset in ["1e04", "1e06", "1e08", "1e10"] {
        for prior_mean in ["zero", "data"] {
            let name = format!("math_offline_mv_exact_{offset}_{prior_mean}");
            worst = worst.max(exact_relative_error(&name, multivariate_t));
        }
    }
    check(
        "multivariate segment marginals against exact sums, relative",
        worst,
        EXACT_RELATIVE,
    );
}

#[test]
fn multivariate_segment_marginals_match_exact_sums_across_regimes() {
    for noise in ["constant", "quiet", "noisy"] {
        let name = format!("math_offline_mv_exact_regimes_{noise}");
        let worst = exact_relative_error(&name, multivariate_t);
        check(
            &format!("multivariate segment marginals, {noise} regimes, relative"),
            worst,
            MV_REGIMES_RELATIVE,
        );
    }
}

#[test]
fn multivariate_t_posterior_matches_the_enumeration() {
    for name in ["const", "geometric", "negative_binomial"] {
        let fixture = Fixture::load(&format!("math_offline_mv_enumeration_{name}"));
        let worst = enumeration_error(&fixture, &multivariate_t(&fixture));
        check(
            &format!("multivariate enumeration, {name} prior"),
            worst,
            ENUMERATION,
        );
    }
}

#[test]
fn one_dimension_is_the_univariate_model() {
    // A Wishart prior in one dimension is a Gamma prior with shape `dof / 2`
    // and rate `Psi / 2`.
    let fixture = Fixture::load("math_offline_segments");
    let data = fixture.values("data");
    let [alpha, beta, kappa, mu] = ["alpha", "beta", "kappa", "mu"].map(|k| fixture.scalar(k));
    let univariate = student_t(&fixture);
    let model = SegmentMultivariateT::new(data, 2.0 * alpha, kappa, &[mu], &[2.0 * beta]).unwrap();
    let mut worst = 0.0_f64;
    for start in 0..data.len() {
        let mut expected = vec![0.0; data.len() - start];
        let mut row = expected.clone();
        univariate.log_marginals(start, &mut expected);
        model.log_marginals(start, &mut row);
        for (a, e) in row.iter().zip(&expected) {
            worst = worst.max((a - e).abs());
        }
    }
    check(
        "one dimension against SegmentStudentT",
        worst,
        MV_ONE_DIMENSION,
    );
}

fn normal_known_variance(fixture: &Fixture) -> SegmentNormalKnownVariance {
    SegmentNormalKnownVariance::new(
        fixture.values("data"),
        fixture.scalar("variance"),
        fixture.scalar("mu"),
        fixture.scalar("prior_variance"),
    )
    .expect("a valid model")
}

fn poisson(fixture: &Fixture) -> SegmentPoisson {
    SegmentPoisson::new(
        fixture.values("data"),
        fixture.scalar("alpha"),
        fixture.scalar("beta"),
    )
    .expect("a valid model")
}

/// The largest error of every row of `math_offline_<name>_segments`.
fn chain_rule_error<L: SegmentLikelihood>(name: &str, model: fn(&Fixture) -> L) -> f64 {
    let fixture = Fixture::load(&format!("math_offline_{name}_segments"));
    let model = model(&fixture);
    (0..model.observations())
        .map(|a| row_error(&model, &fixture, "loglik", a, |_| 1.0))
        .fold(0.0, f64::max)
}

#[test]
fn normal_and_poisson_segment_marginals_match_the_scipy_chain_rule() {
    check(
        "Normal segment marginals against scipy.stats.norm",
        chain_rule_error("normal", normal_known_variance),
        SEGMENTS,
    );
    check(
        "Poisson segment marginals against scipy.stats.nbinom",
        chain_rule_error("poisson", poisson),
        SEGMENTS,
    );
}

#[test]
fn normal_segment_marginals_match_exact_sums_far_from_zero() {
    let mut worst = 0.0_f64;
    for offset in ["1e04", "1e06", "1e08", "1e10"] {
        for prior_mean in ["zero", "data"] {
            let name = format!("math_offline_normal_exact_{offset}_{prior_mean}");
            worst = worst.max(exact_relative_error(&name, normal_known_variance));
        }
    }
    check(
        "Normal segment marginals against exact sums, relative",
        worst,
        EXACT_RELATIVE,
    );
}

#[test]
fn student_t_and_normal_segment_marginals_match_exact_sums_across_regimes() {
    let mut worst = 0.0_f64;
    for noise in ["constant", "quiet", "noisy"] {
        let name = format!("math_offline_exact_regimes_{noise}");
        worst = worst.max(exact_relative_error(&name, student_t));
        let name = format!("math_offline_normal_exact_regimes_{noise}");
        worst = worst.max(exact_relative_error(&name, normal_known_variance));
    }
    check(
        "Student-t and Normal segment marginals across regimes, relative",
        worst,
        EXACT_RELATIVE,
    );
}

#[test]
fn poisson_segment_marginals_match_60_digit_arithmetic() {
    let mut worst = 0.0_f64;
    for offset in ["0e00", "1e04", "1e06", "1e08", "1e10"] {
        let name = format!("math_offline_poisson_exact_{offset}");
        worst = worst.max(exact_relative_error(&name, poisson));
    }
    check(
        "Poisson segment marginals against 60 digits, relative",
        worst,
        POISSON_EXACT_RELATIVE,
    );

    let fixture = Fixture::load("math_offline_poisson_exact_large_alpha");
    let model = poisson(&fixture);
    let worst = fixture
        .indices("starts")
        .into_iter()
        .map(|start| row_error(&model, &fixture, "loglik", start, |_| 1.0))
        .fold(0.0, f64::max);
    check(
        "Poisson segment marginals with a prior shape of 1e6",
        worst,
        POISSON_LARGE_ALPHA,
    );
}

#[test]
fn normal_and_poisson_posteriors_match_the_enumeration() {
    for name in ["const", "geometric", "negative_binomial"] {
        let fixture = Fixture::load(&format!("math_offline_normal_enumeration_{name}"));
        let worst = enumeration_error(&fixture, &normal_known_variance(&fixture));
        check(
            &format!("Normal enumeration, {name} prior"),
            worst,
            ENUMERATION,
        );
        let fixture = Fixture::load(&format!("math_offline_poisson_enumeration_{name}"));
        let worst = enumeration_error(&fixture, &poisson(&fixture));
        check(
            &format!("Poisson enumeration, {name} prior"),
            worst,
            ENUMERATION,
        );
    }
}

fn independent_features(fixture: &Fixture) -> SegmentIndependentFeatures {
    SegmentIndependentFeatures::new(fixture.values("data"), fixture.scalar("dims") as usize)
        .expect("a valid model")
}

fn full_covariance(fixture: &Fixture) -> SegmentFullCovariance {
    SegmentFullCovariance::new(fixture.values("data"), fixture.scalar("dims") as usize)
        .expect("a valid model")
}

/// The largest error of every row of a fixture.
fn all_rows_error<L: SegmentLikelihood>(name: &str, model: fn(&Fixture) -> L) -> f64 {
    let fixture = Fixture::load(name);
    let model = model(&fixture);
    (0..model.observations())
        .map(|a| row_error(&model, &fixture, "loglik", a, |_| 1.0))
        .fold(0.0, f64::max)
}

#[test]
fn xuan_murphy_segment_marginals_match_the_scipy_chain_rule() {
    let mut worst = 0.0_f64;
    for dimensions in ["segments", "segments_one_dimension"] {
        worst = worst
            .max(all_rows_error(
                &format!("math_offline_independent_{dimensions}"),
                independent_features,
            ))
            .max(all_rows_error(
                &format!("math_offline_full_{dimensions}"),
                full_covariance,
            ));
    }
    check(
        "Xuan and Murphy segment marginals against scipy",
        worst,
        SEGMENTS,
    );
}

#[test]
fn xuan_murphy_segment_marginals_match_exact_sums() {
    let mut worst = 0.0_f64;
    for series in [
        "1e04",
        "1e06",
        "1e08",
        "1e10",
        "dimension_offsets",
        "regimes_constant",
        "regimes_quiet",
        "regimes_noisy",
    ] {
        worst = worst
            .max(exact_relative_error(
                &format!("math_offline_independent_exact_{series}"),
                independent_features,
            ))
            .max(exact_relative_error(
                &format!("math_offline_full_exact_{series}"),
                full_covariance,
            ));
    }
    check(
        "Xuan and Murphy segment marginals against exact sums, relative",
        worst,
        EXACT_RELATIVE,
    );
}

#[test]
fn xuan_murphy_posteriors_match_the_enumeration() {
    for name in ["const", "geometric", "negative_binomial"] {
        let fixture = Fixture::load(&format!("math_offline_independent_enumeration_{name}"));
        let worst = enumeration_error(&fixture, &independent_features(&fixture));
        check(
            &format!("independent features enumeration, {name} prior"),
            worst,
            ENUMERATION,
        );
        let fixture = Fixture::load(&format!("math_offline_full_enumeration_{name}"));
        let worst = enumeration_error(&fixture, &full_covariance(&fixture));
        check(
            &format!("full covariance enumeration, {name} prior"),
            worst,
            ENUMERATION,
        );
    }
}

#[test]
fn one_feature_is_the_same_model_with_either_covariance() {
    // With one dimension the two formulas are the same.
    let fixture = Fixture::load("math_offline_independent_segments_one_dimension");
    let independent = independent_features(&fixture);
    let full = full_covariance(&fixture);
    let n = independent.observations();
    let mut worst = 0.0_f64;
    for start in 0..n {
        let mut expected = vec![0.0; n - start];
        let mut row = vec![0.0; n - start];
        independent.log_marginals(start, &mut expected);
        full.log_marginals(start, &mut row);
        for (a, e) in row.iter().zip(&expected) {
            worst = worst.max((a - e).abs());
        }
    }
    check("full covariance in one dimension", worst, MV_ONE_DIMENSION);
}

fn columns<L: SegmentLikelihood>(
    fixture: &Fixture,
    model: impl FnMut(&[f64]) -> Result<L, Error>,
) -> PerDimension<L> {
    PerDimension::new(
        fixture.values("data"),
        fixture.scalar("dims") as usize,
        model,
    )
    .expect("a valid model")
}

#[test]
fn a_scalar_model_on_several_dimensions_sums_their_chain_rules() {
    fn student_t_columns(fixture: &Fixture) -> PerDimension<SegmentStudentT> {
        let [alpha, beta, kappa, mu] =
            ["alpha", "beta", "kappa", "mu"].map(|name| fixture.scalar(name));
        columns(fixture, |column| {
            SegmentStudentT::new(column, alpha, beta, kappa, mu)
        })
    }
    fn normal_columns(fixture: &Fixture) -> PerDimension<SegmentNormalKnownVariance> {
        let [variance, mu, prior_variance] =
            ["variance", "mu", "prior_variance"].map(|name| fixture.scalar(name));
        columns(fixture, |column| {
            SegmentNormalKnownVariance::new(column, variance, mu, prior_variance)
        })
    }
    fn poisson_columns(fixture: &Fixture) -> PerDimension<SegmentPoisson> {
        let [alpha, beta] = ["alpha", "beta"].map(|name| fixture.scalar(name));
        columns(fixture, |column| SegmentPoisson::new(column, alpha, beta))
    }
    let worst = all_rows_error("math_offline_columns_student_t", student_t_columns)
        .max(all_rows_error(
            "math_offline_columns_normal",
            normal_columns,
        ))
        .max(all_rows_error(
            "math_offline_columns_poisson",
            poisson_columns,
        ));
    check(
        "scalar models on 3 dimensions against scipy",
        worst,
        SEGMENTS,
    );
}

#[test]
fn one_column_is_the_scalar_model() {
    let fixture = Fixture::load("math_offline_segments");
    let scalar = student_t(&fixture);
    let [alpha, beta, kappa, mu] =
        ["alpha", "beta", "kappa", "mu"].map(|name| fixture.scalar(name));
    let wrapped = PerDimension::new(fixture.values("data"), 1, |column| {
        SegmentStudentT::new(column, alpha, beta, kappa, mu)
    })
    .unwrap();
    assert_eq!(wrapped.dims(), 1);
    let n = scalar.observations();
    assert_eq!(wrapped.observations(), n);
    for start in 0..n {
        let mut expected = vec![0.0; n - start];
        let mut row = vec![0.0; n - start];
        scalar.log_marginals(start, &mut expected);
        wrapped.log_marginals(start, &mut row);
        assert_eq!(row, expected);
    }
}

fn tabulated_fixtures() -> Vec<Fixture> {
    let mut fixtures = Vec::new();
    for prior in ["const", "geometric", "negative_binomial"] {
        for kind in ["possible", "impossible"] {
            for seed in 0..4 {
                let name = format!("math_offline_table_{prior}_{kind}_{seed}");
                fixtures.push(Fixture::load(&name));
            }
        }
    }
    fixtures
}

/// The largest relative error of the table over the tabulated fixtures
/// whose name contains `kind`.
fn products_error(products: &ProductSettings, kind: &str) -> f64 {
    tabulated_fixtures()
        .iter()
        .filter(|fixture| fixture.name().contains(kind))
        .map(|fixture| {
            let (likelihood, prior) = (Tabulated::load(fixture), length_prior(fixture));
            let (_, _, pcp) = detect(&likelihood, &prior, products);
            table_error(fixture, &pcp, |e| e)
        })
        .fold(0.0, f64::max)
}

#[test]
fn row_products_match_the_enumeration_with_every_set_of_constants() {
    for (name, block, log_range, log_floor) in SETTINGS {
        let worst = products_error(&settings(block, log_range, log_floor, 37.0), "");
        check(&format!("tabulated, {name}"), worst, TABLE_RELATIVE);
    }
}

#[test]
fn marginals_match_the_enumeration_with_impossible_segments() {
    let mut worst = 0.0_f64;
    for fixture in tabulated_fixtures() {
        let (likelihood, prior) = (Tabulated::load(&fixture), length_prior(&fixture));
        let marginals = offline_changepoint_marginals(&likelihood, &prior).unwrap();
        let expected = expected_marginals(&fixture, marginals.len());
        worst = worst.max(marginal_error(&marginals, &expected, |e| e));
    }
    check("tabulated marginals", worst, TABLE_RELATIVE);
}

/// The enumeration tests have teeth, and both paths of a row are right
/// alone. A margin that accepts every product gives a wrong table with the
/// small constants and the right one with the defaults, which leave nothing
/// out of nine points. A margin that accepts no product sends every column
/// with something left out to the sum of logarithms.
#[test]
fn the_bound_decides_between_the_product_and_the_sum_of_logarithms() {
    let (_, block, log_range, log_floor) = SETTINGS[4];
    let accept_all = products_error(&settings(block, log_range, log_floor, -1e300), "_possible");
    println!("every product accepted, small constants: {accept_all:.3e}");
    assert!(accept_all > 1e-3, "{accept_all:e}");

    let (_, block, log_range, log_floor) = SETTINGS[0];
    let products_alone = products_error(&settings(block, log_range, log_floor, -1e300), "");
    check(
        "products alone, default constants",
        products_alone,
        TABLE_RELATIVE,
    );

    let (_, block, log_range, log_floor) = SETTINGS[5];
    let logs_alone = products_error(&settings(block, log_range, log_floor, 1e300), "");
    check("sum of logarithms alone", logs_alone, TABLE_RELATIVE);
}

#[test]
fn log_values_match_the_enumeration_far_below_f64() {
    let fixture = Fixture::load("math_offline_table_deep");
    let (likelihood, prior) = (Tabulated::load(&fixture), length_prior(&fixture));
    let side = likelihood.observations() - 1;
    for (name, block, log_range, log_floor) in SETTINGS {
        let products = settings(block, log_range, log_floor, 37.0);
        let (_, _, pcp) = detect(&likelihood, &prior, &products);
        let (mut worst, mut below) = (0.0_f64, 0);
        for j in 0..side {
            let expected = fixture.values(&format!("log_pcp.{j}"));
            for (actual, e) in pcp[j * side..(j + 1) * side].iter().zip(expected) {
                assert_eq!(actual.is_finite(), e.is_finite(), "{name}: row {j}");
                if e.is_finite() {
                    worst = worst.max((actual - e).abs());
                    below += usize::from(*e < -745.0);
                }
            }
        }
        assert!(below > 10, "{below} entries below exp(-745)");
        check(&format!("deep table, {name}"), worst, DEEP);
    }
}

fn log_error(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| {
            assert_eq!(a.is_finite(), e.is_finite());
            if e.is_finite() {
                (a - e).abs()
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max)
}

#[test]
fn tables_agree_with_torch_on_level_shifts() {
    let fixture = Fixture::load("torch_offline_jumps");
    let (model, prior) = (student_t(&fixture), length_prior(&fixture));
    let tables = offline_changepoint_detection(&model, &prior).unwrap();
    let n = tables.observations();
    let side = n - 1;

    let mut worst = log_error(tables.log_evidence(), fixture.values("q"));
    for a in fixture.indices("starts") {
        let row = &tables.log_segment()[a * n + a..(a + 1) * n];
        worst = worst.max(log_error(row, fixture.values(&format!("loglik.{a}"))));
        assert!(tables.log_segment()[a * n..a * n + a]
            .iter()
            .all(|&v| v == f64::NEG_INFINITY));
    }
    let pcp = tables.log_changepoint();
    let mut below = 0;
    for j in fixture.indices("rows") {
        let row = &pcp[j * side..(j + 1) * side];
        worst = worst.max(log_error(row, fixture.values(&format!("pcp.{j}"))));
        below += row.iter().filter(|v| v.is_finite() && **v < -745.0).count();
    }
    assert!(below > 100, "{below} entries below exp(-745)");
    // Every row of the table has the finite entries that Torch has.
    for (j, expected) in fixture.indices("finite").into_iter().enumerate() {
        let finite = pcp[j * side..(j + 1) * side]
            .iter()
            .filter(|v| v.is_finite())
            .count();
        assert_eq!(finite, expected, "row {j}");
    }
    let marginals = offline_changepoint_marginals(&model, &prior).unwrap();
    worst = worst.max(log_error(&marginals, fixture.values("marginals")));
    check("Torch tables on level shifts", worst, TORCH);

    // Both sides against exact sums.
    let (mut crate_error, mut torch_error) = (0.0_f64, 0.0_f64);
    for a in fixture.indices("starts").into_iter().skip(1) {
        crate_error = crate_error.max(row_error(&model, &fixture, "exact", a, |_| 1.0));
        let exact = fixture.values(&format!("exact.{a}"));
        torch_error = torch_error.max(log_error(fixture.values(&format!("loglik.{a}")), exact));
    }
    println!("against exact sums: crate {crate_error:.3e}, Torch {torch_error:.3e}");
    assert!(crate_error <= TORCH, "{crate_error:e}");
}

#[test]
fn a_constant_prior_is_the_table_of_its_logarithm() {
    let prior = LengthPrior::constant(0.125, 5).unwrap();
    assert_eq!(
        prior,
        LengthPrior::from_log_mass(&[0.125_f64.ln(); 5]).unwrap()
    );
    assert_eq!(prior.lengths(), 5);
    assert_eq!(prior.log_mass(5), 0.125_f64.ln());
    for p in [0.0, -0.5, 1.5, f64::NAN] {
        assert!(matches!(
            LengthPrior::constant(p, 5),
            Err(Error::InvalidLengthPrior { length: 1, .. })
        ));
    }
}

#[test]
fn short_series_have_the_shapes_of_the_python_function() {
    let prior = LengthPrior::constant(0.5, 1).unwrap();
    let one = SegmentStudentT::new(&[0.7], 1.0, 1.0, 1.0, 0.0).unwrap();
    let tables = offline_changepoint_detection(&one, &prior).unwrap();
    assert_eq!(tables.log_evidence().len(), 1);
    assert_eq!(tables.log_evidence()[0], tables.log_segment()[0]);
    assert!(tables.log_changepoint().is_empty());
    assert!(tables.log_marginals().is_empty());
    assert!(offline_changepoint_marginals(&one, &prior)
        .unwrap()
        .is_empty());

    // Two observations: one changepoint position. The unsplit series has
    // prior probability 1 - g(1).
    let two = SegmentStudentT::new(&[0.7, -5.0], 1.0, 1.0, 1.0, 0.0).unwrap();
    let tables = offline_changepoint_detection(&two, &prior).unwrap();
    let p = tables.log_segment();
    let split = p[0] + p[3] + 0.5_f64.ln();
    let whole = p[1] + 0.5_f64.ln();
    let expected = split - (split.exp() + whole.exp()).ln();
    assert!((tables.log_changepoint()[0] - expected).abs() < 1e-14);
    let marginals = offline_changepoint_marginals(&two, &prior).unwrap();
    assert!((marginals[0] - expected).abs() < 1e-14);
}

#[test]
fn invalid_input_is_rejected() {
    let data = [0.1, 0.4, -0.3, 2.0];
    let model = SegmentStudentT::new(&data, 1.0, 1.0, 1.0, 0.0).unwrap();
    let prior = LengthPrior::constant(0.2, 4).unwrap();

    for (name, arguments) in [
        ("alpha", [0.0, 1.0, 1.0, 0.0]),
        ("beta", [1.0, -1.0, 1.0, 0.0]),
        ("kappa", [1.0, 1.0, f64::INFINITY, 0.0]),
        ("mu", [1.0, 1.0, 1.0, f64::NAN]),
    ] {
        let [alpha, beta, kappa, mu] = arguments;
        let error = SegmentStudentT::new(&data, alpha, beta, kappa, mu).unwrap_err();
        assert!(matches!(error, Error::InvalidPrior { name: n, .. } if n == name));
    }
    let new = |data: &[f64]| SegmentStudentT::new(data, 1.0, 1.0, 1.0, 0.0).unwrap_err();
    assert_eq!(new(&[]), Error::EmptyData);
    assert_eq!(
        new(&[0.0, f64::NAN]),
        Error::NonFiniteObservation { index: 1 }
    );
    assert_eq!(new(&[1e200, -1e200]), Error::ScatterOverflow);

    // The scatter of this series is finite, though the square of the
    // distance between its two observations is not.
    let wide = [0.0, 1.5e154];
    let mut row = [0.0; 2];
    SegmentStudentT::new(&wide, 1.0, 1.0, 1.0, 0.0)
        .unwrap()
        .log_marginals(0, &mut row);
    assert!(row.iter().all(|value| value.is_finite()), "{row:?}");
    SegmentNormalKnownVariance::new(&wide, 1.0, 0.0, 1.0)
        .unwrap()
        .log_marginals(0, &mut row);
    assert!(row.iter().all(|value| value.is_finite()), "{row:?}");

    assert!(matches!(
        LengthPrior::from_log_mass(&[-1.0, f64::NAN]),
        Err(Error::InvalidLengthPrior { length: 2, .. })
    ));
    assert!(matches!(
        LengthPrior::from_log_mass(&[0.5]),
        Err(Error::InvalidLengthPrior { length: 1, .. })
    ));
    let short = LengthPrior::constant(0.2, 2).unwrap();
    let expected = Error::LengthPriorTooShort {
        lengths: 2,
        observations: 4,
    };
    assert_eq!(
        offline_changepoint_detection(&model, &short).unwrap_err(),
        expected
    );
    assert_eq!(
        offline_changepoint_marginals(&model, &short).unwrap_err(),
        expected
    );
    // Mass 1.2 on the lengths 1 to 3. The length 4 is never read.
    let heavy = LengthPrior::constant(0.4, 3).unwrap();
    for error in [
        offline_changepoint_detection(&model, &heavy).unwrap_err(),
        offline_changepoint_marginals(&model, &heavy).unwrap_err(),
    ] {
        assert!(matches!(
            error,
            Error::LengthPriorMass {
                observations: 4,
                ..
            }
        ));
    }

    let (mut q, mut p, mut pcp) = (vec![0.0; 4], vec![0.0; 16], vec![0.0; 9]);
    let mut run = |products: &ProductSettings, q: &mut [f64], stop: bool| {
        offline_changepoint_detection_into(
            &model,
            &prior,
            products,
            q,
            &mut p,
            &mut pcp,
            &mut || stop,
        )
    };
    let defaults = ProductSettings::default();
    assert_eq!(run(&defaults, &mut q, false), Ok(()));
    assert_eq!(
        run(&defaults, &mut q[..3], false),
        Err(Error::BufferLength {
            name: "q",
            expected: 4,
            got: 3
        })
    );
    assert_eq!(run(&defaults, &mut q, true), Err(Error::Interrupted));
    for bad in [
        settings(0, 100.0, -600.0, 37.0),
        settings(32, 140.0, -600.0, 37.0),
        settings(32, -1.0, -600.0, 37.0),
        settings(32, 100.0, -600.0, f64::NAN),
    ] {
        assert_eq!(run(&bad, &mut q, false), Err(Error::InvalidProductSettings));
    }
    assert_eq!(
        offline_changepoint_marginals_with(&model, &prior, &mut || true),
        Err(Error::Interrupted)
    );
}

#[test]
fn the_multivariate_model_rejects_invalid_input() {
    let data = [0.1, 0.4, -0.3, 2.0, 1.5, -0.7];
    let (mu, psi) = ([0.0, 0.0], [3.0, 0.5, 0.5, 2.0]);
    let new = |data: &[f64], dof: f64, kappa: f64, mu: &[f64], psi: &[f64]| {
        SegmentMultivariateT::new(data, dof, kappa, mu, psi).map(|model| model.observations())
    };
    assert_eq!(new(&data, 3.0, 1.0, &mu, &psi), Ok(3));
    // The lower triangle is the matrix.
    assert_eq!(new(&data, 3.0, 1.0, &mu, &[3.0, f64::NAN, 0.5, 2.0]), Ok(3));

    for (name, dof, kappa, mu) in [
        ("dof", 1.0, 1.0, mu),
        ("dof", f64::INFINITY, 1.0, mu),
        ("dof", 1e307, 1.0, mu),
        ("kappa", 3.0, 0.0, mu),
        ("kappa", 3.0, f64::NAN, mu),
        ("mu", 3.0, 1.0, [0.0, f64::INFINITY]),
        // The square of the distance to the data overflows.
        ("mu", 3.0, 1.0, [0.0, 1e200]),
    ] {
        let error = new(&data, dof, kappa, &mu, &psi).unwrap_err();
        assert!(
            matches!(error, Error::InvalidPrior { name: n, .. } if n == name),
            "{name}: {error:?}"
        );
    }
    for indefinite in [[1.0, 2.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0]] {
        assert_eq!(
            new(&data, 3.0, 1.0, &mu, &indefinite),
            Err(Error::NotPositiveDefinite { name: "psi" })
        );
    }
    for (name, expected, data, mu, psi) in [
        ("mu", 1, &data[..], &[][..], &[][..]),
        ("psi", 4, &data[..], &mu[..], &psi[..3]),
        ("data", 6, &data[..5], &mu[..], &psi[..]),
    ] {
        let error = new(data, 3.0, 1.0, mu, psi).unwrap_err();
        assert!(
            matches!(error, Error::BufferLength { name: n, expected: e, .. } if n == name && e == expected),
            "{name}: {error:?}"
        );
    }
    assert_eq!(new(&[], 3.0, 1.0, &mu, &psi), Err(Error::EmptyData));
    assert_eq!(
        new(&[0.0, 0.0, 0.0, f64::NAN], 3.0, 1.0, &mu, &psi),
        Err(Error::NonFiniteObservation { index: 1 })
    );
    assert_eq!(
        new(&[1e200, 0.0, -1e200, 0.0], 3.0, 1.0, &mu, &psi),
        Err(Error::ScatterOverflow)
    );
}

#[test]
fn the_normal_model_rejects_invalid_input() {
    let data = [0.1, 0.4, -0.3, 2.0];
    let new = |data: &[f64], variance: f64, mu: f64, prior_variance: f64| {
        SegmentNormalKnownVariance::new(data, variance, mu, prior_variance)
            .map(|model| model.observations())
    };
    assert_eq!(new(&data, 1.0, 0.0, 1.0), Ok(4));
    for (name, variance, mu, prior_variance) in [
        ("variance", 0.0, 0.0, 1.0),
        ("variance", f64::INFINITY, 0.0, 1.0),
        ("variance", f64::NAN, 0.0, 1.0),
        ("prior_variance", 1.0, 0.0, -2.0),
        ("prior_variance", 1.0, 0.0, f64::INFINITY),
        // Times the 4 observations it is beyond `f64`.
        ("prior_variance", 1.0, 0.0, 1e308),
        ("mu", 1.0, f64::NAN, 1.0),
        ("mu", 1.0, f64::NEG_INFINITY, 1.0),
    ] {
        let error = new(&data, variance, mu, prior_variance).unwrap_err();
        assert!(
            matches!(error, Error::InvalidPrior { name: n, .. } if n == name),
            "{name}: {error:?}"
        );
    }
    assert_eq!(new(&[], 1.0, 0.0, 1.0), Err(Error::EmptyData));
    assert_eq!(
        new(&[0.0, f64::INFINITY], 1.0, 0.0, 1.0),
        Err(Error::NonFiniteObservation { index: 1 })
    );
    assert_eq!(
        new(&[1e200, -1e200], 1.0, 0.0, 1.0),
        Err(Error::ScatterOverflow)
    );
}

#[test]
fn the_poisson_model_rejects_invalid_input() {
    let data = [3.0, 0.0, 7.0, 2.0];
    let new = |data: &[f64], alpha: f64, beta: f64| {
        SegmentPoisson::new(data, alpha, beta).map(|model| model.observations())
    };
    assert_eq!(new(&data, 1.0, 1.0), Ok(4));
    for (name, alpha, beta) in [
        ("alpha", 0.0, 1.0),
        ("alpha", f64::INFINITY, 1.0),
        ("alpha", f64::NAN, 1.0),
        // `alpha ln(1 + n / beta)` is beyond `f64`.
        ("alpha", 1e307, 1e-300),
        ("beta", 1.0, -1.0),
        ("beta", 1.0, f64::INFINITY),
    ] {
        let error = new(&data, alpha, beta).unwrap_err();
        assert!(
            matches!(error, Error::InvalidPrior { name: n, .. } if n == name),
            "{name}: {error:?}"
        );
    }
    assert_eq!(new(&[], 1.0, 1.0), Err(Error::EmptyData));
    assert_eq!(
        new(&[1.0, 2.0, f64::NAN], 1.0, 1.0),
        Err(Error::NonFiniteObservation { index: 2 })
    );
    for bad in [-1.0, 2.5, 1e-300] {
        assert_eq!(
            new(&[1.0, bad], 1.0, 1.0),
            Err(Error::NotACount { index: 1 })
        );
    }
    // 2^53 is where the sum of the counts stops being exact.
    let half = 4_503_599_627_370_496.0;
    assert_eq!(new(&[half, half - 1.0], 1.0, 1.0), Ok(2));
    assert_eq!(new(&[half, half], 1.0, 1.0), Err(Error::CountOverflow));
    assert_eq!(new(&[1e300], 1.0, 1.0), Err(Error::CountOverflow));
}

#[test]
fn extreme_priors_give_no_nan() {
    // Every value is finite or -inf, at the edges of what the constructors
    // accept.
    let counts = [0.0, 4_503_599_627_370_496.0, 3.0, 0.0];
    let levels = [1e150, -1e150, 0.0, 1e-300];
    let mut models: Vec<Box<dyn SegmentLikelihood>> = Vec::new();
    for (alpha, beta) in [
        (1e-300, 1e-300),
        (1e300, 1e300),
        (1e300, 1e-300),
        (5e-324, 1.0),
    ] {
        models.push(Box::new(SegmentPoisson::new(&counts, alpha, beta).unwrap()));
    }
    for (variance, mu, prior_variance) in [
        (1e-300, 0.0, 1e-300),
        (1e300, 1e300, 1e300),
        (5e-324, -1e308, 1e307),
    ] {
        models.push(Box::new(
            SegmentNormalKnownVariance::new(&levels, variance, mu, prior_variance).unwrap(),
        ));
    }
    for model in &models {
        for start in 0..4 {
            let mut row = vec![f64::NAN; 4 - start];
            model.log_marginals(start, &mut row);
            assert!(
                row.iter().all(|v| !v.is_nan() && *v < f64::INFINITY),
                "{row:?}"
            );
        }
    }
}

#[test]
fn the_xuan_murphy_models_reject_invalid_input() {
    type New = fn(&[f64], usize) -> Result<usize, Error>;
    let independent: New =
        |data, dims| SegmentIndependentFeatures::new(data, dims).map(|model| model.dims());
    let full: New = |data, dims| SegmentFullCovariance::new(data, dims).map(|model| model.dims());
    for new in [independent, full] {
        assert_eq!(new(&[0.1, 0.4, -0.3, 2.0], 2), Ok(2));
        assert_eq!(new(&[0.1, 0.4], 0), Err(Error::ZeroDimensions));
        assert_eq!(
            new(&[0.1, 0.4, -0.3], 2),
            Err(Error::BufferLength {
                name: "data",
                expected: 4,
                got: 3
            })
        );
        assert_eq!(new(&[], 2), Err(Error::EmptyData));
        assert_eq!(
            new(&[0.0, 1.0, 2.0, f64::NAN], 2),
            Err(Error::NonFiniteObservation { index: 1 })
        );
        // A constant series has no scatter, and its squares still overflow.
        assert_eq!(new(&[1e200, 1e200], 1), Err(Error::SquaresOverflow));
    }
}

#[test]
fn the_xuan_murphy_models_give_no_nan_at_the_end_of_the_range() {
    // The squares sum to a finite value, and the sums of a segment round
    // beyond it.
    let data = [7e153, -7e153, 7e153, 1e-300, 0.0, 1e153];
    let models: [Box<dyn SegmentLikelihood>; 4] = [
        Box::new(SegmentIndependentFeatures::new(&data, 1).unwrap()),
        Box::new(SegmentIndependentFeatures::new(&data, 2).unwrap()),
        Box::new(SegmentFullCovariance::new(&data, 2).unwrap()),
        Box::new(SegmentFullCovariance::new(&data, 3).unwrap()),
    ];
    for model in &models {
        let n = model.observations();
        for start in 0..n {
            let mut row = vec![f64::NAN; n - start];
            model.log_marginals(start, &mut row);
            assert!(
                row.iter().all(|v| !v.is_nan() && *v < f64::INFINITY),
                "{row:?}"
            );
        }
    }
}

#[test]
fn a_model_per_dimension_rejects_invalid_input() {
    let new = |data: &[f64], dims: usize| {
        PerDimension::new(data, dims, |column| SegmentPoisson::new(column, 1.0, 1.0))
            .map(|model| (model.dims(), model.observations()))
    };
    assert_eq!(new(&[3.0, 0.0, 7.0, 2.0, 1.0, 1.0], 3), Ok((3, 2)));
    assert_eq!(new(&[3.0, 0.0], 0), Err(Error::ZeroDimensions));
    assert_eq!(
        new(&[3.0, 0.0, 7.0], 2),
        Err(Error::BufferLength {
            name: "data",
            expected: 4,
            got: 3
        })
    );
    assert_eq!(new(&[], 2), Err(Error::EmptyData));
    // The index counts observations: the value 2.5 is in the third one.
    assert_eq!(
        new(&[3.0, 0.0, 7.0, 2.0, 1.0, 2.5], 2),
        Err(Error::NotACount { index: 2 })
    );
    // The first observation with an error, in any dimension.
    assert_eq!(
        new(&[3.0, 0.0, 7.0, -2.0, 1.5, 2.0, f64::NAN, 1.0], 2),
        Err(Error::NotACount { index: 1 })
    );
    assert_eq!(
        new(&[3.0, f64::NAN, 7.0, -2.0], 2),
        Err(Error::NonFiniteObservation { index: 0 })
    );
    // Each dimension has its own sum of counts.
    let half = 4_503_599_627_370_496.0;
    assert_eq!(new(&[half, half, 1.0, 1.0], 2), Ok((2, 2)));
    assert_eq!(new(&[half, 1.0, half, 1.0], 2), Err(Error::CountOverflow));
}
