"""
Tests for hyperparameter learning of the online model (``learning``).

``math`` tests check ``online_log_evidence`` against computations that share
no code with it: an exhaustive sum over every segmentation of a short series
and a NumPy run-length recursion (Adams & MacKay), both scoring segments
with one-step ``scipy.stats`` predictive densities and conjugate updates
written out here, where the library uses closed-form segment marginals and
a recursion over the start of the last segment. Gradients are checked
against finite differences. ``behavior`` tests pin the agreement with the
offline detector's evidence, the fitting helper on synthetic data drawn from
the model (as a rate over seeds), the contract and the input checks.
"""

import itertools
import math

import numpy as np
import pytest
import torch
from scipy import stats
from scipy.special import logsumexp

from bayesian_changepoint_detection import (
    OnlineFit,
    fit_online_hyperparameters,
    get_map_changepoints,
    offline_changepoint_detection,
    offline_likelihoods,
    online_changepoint_detection,
    online_likelihoods,
    online_log_evidence,
)

# --- Independent reference: one-step predictives with scipy.stats ----------


class StudentTPredictive:
    """Normal-Gamma posterior; Student t predictive (Murphy 2007, eq. 100)."""

    def __init__(self, alpha, beta, kappa, mu):
        self.alpha, self.beta, self.kappa, self.mu = alpha, beta, kappa, mu

    def logpdf(self, x):
        scale = math.sqrt(self.beta * (self.kappa + 1) / (self.alpha * self.kappa))
        return stats.t.logpdf(x, df=2 * self.alpha, loc=self.mu, scale=scale)

    def update(self, x):
        a, b, k, m = self.alpha, self.beta, self.kappa, self.mu
        return StudentTPredictive(
            a + 0.5, b + k * (x - m) ** 2 / (2 * (k + 1)), k + 1, (k * m + x) / (k + 1)
        )


class NormalKnownVariancePredictive:
    """Normal posterior on the mean; Normal predictive."""

    def __init__(self, variance, mu, prior_variance):
        self.variance, self.mu, self.var = variance, mu, prior_variance

    def logpdf(self, x):
        return stats.norm.logpdf(
            x, loc=self.mu, scale=math.sqrt(self.var + self.variance)
        )

    def update(self, x):
        var = 1 / (1 / self.var + 1 / self.variance)
        mu = var * (self.mu / self.var + x / self.variance)
        return NormalKnownVariancePredictive(self.variance, mu, var)


class PoissonPredictive:
    """Gamma posterior on the rate; negative-binomial predictive."""

    def __init__(self, alpha, beta):
        self.alpha, self.beta = alpha, beta

    def logpdf(self, x):
        return stats.nbinom.logpmf(x, self.alpha, self.beta / (self.beta + 1))

    def update(self, x):
        return PoissonPredictive(self.alpha + x, self.beta + 1)


CASES = {
    "student_t": (online_likelihoods.StudentT, StudentTPredictive),
    "normal_known_variance": (
        online_likelihoods.NormalKnownVariance,
        NormalKnownVariancePredictive,
    ),
    "poisson": (online_likelihoods.Poisson, PoissonPredictive),
}

PARAMETERS = {
    "student_t": [
        dict(alpha=0.1, beta=0.1, kappa=1.0, mu=0.0),
        dict(alpha=2.5, beta=0.7, kappa=0.05, mu=1.3),
        dict(alpha=24.0, beta=60.0, kappa=3.0, mu=0.5),  # Stirling branch
    ],
    "normal_known_variance": [
        dict(variance=1.0, mu=0.0, prior_variance=1.0),
        dict(variance=0.3, mu=-0.8, prior_variance=12.0),
    ],
    "poisson": [
        dict(alpha=1.0, beta=1.0),
        dict(alpha=6.0, beta=0.4),
        dict(alpha=25.0, beta=5.0),  # Stirling branch
    ],
}


def series(case, T, seed):
    rng = np.random.default_rng(seed)
    half = T // 2
    if case == "poisson":
        return np.concatenate([rng.poisson(2.0, half), rng.poisson(7.0, T - half)])
    return np.concatenate([rng.normal(0, 1, half), rng.normal(2.5, 0.6, T - half)])


def chain_rule_log_marginal(predictive, segment):
    total = 0.0
    for x in segment:
        total += predictive.logpdf(x)
        predictive = predictive.update(x)
    return total


def enumerated_log_evidence(x, lam, predictive):
    """Sum over all 2^(T-1) segmentations; each gap between consecutive
    observations is a changepoint with probability H = 1/lam."""
    T, H = len(x), 1.0 / lam
    log_h = math.log(H)
    log_s = math.log1p(-H) if H < 1 else -math.inf
    terms = []
    for gaps in itertools.product([False, True], repeat=T - 1):
        bounds = [0] + [i + 1 for i, cut in enumerate(gaps) if cut] + [T]
        cuts = sum(gaps)
        prior = cuts * log_h + ((T - 1 - cuts) * log_s if cuts < T - 1 else 0.0)
        if prior == -math.inf:
            continue
        terms.append(
            prior
            + sum(
                chain_rule_log_marginal(predictive, x[a:b])
                for a, b in zip(bounds, bounds[1:])
            )
        )
    return logsumexp(terms)


def run_length_log_evidence(x, lam, predictive):
    """Adams & MacKay's recursion in NumPy, accumulating the log of each
    step's normalizer: Turner et al. (2009), eq. 3."""
    H = 1.0 / lam
    log_R = np.array([0.0])
    models = [predictive]
    total = 0.0
    for value in x:
        joint = log_R + np.array([m.logpdf(value) for m in models])
        step = logsumexp(joint)
        total += step
        log_R = np.concatenate([[math.log(H)], joint - step + math.log1p(-H)])
        models = [predictive] + [m.update(value) for m in models]
    return total


# --- math -----------------------------------------------------------------


CASE_PARAMETERS = [
    pytest.param(case, which, id=f"{case}-{which}")
    for case, sets in PARAMETERS.items()
    for which in range(len(sets))
]


@pytest.mark.math
@pytest.mark.parametrize("case, which", CASE_PARAMETERS)
@pytest.mark.parametrize("lam", [1.0, 1.6, 7.0, 250.0])
def test_evidence_equals_sum_over_all_segmentations(case, which, lam):
    likelihood, predictive = CASES[case]
    params = PARAMETERS[case][which]
    x = series(case, 8, seed=which)
    expected = enumerated_log_evidence(x, lam, predictive(**params))
    got = online_log_evidence(x, likelihood, lam, **params)
    assert got.item() == pytest.approx(expected, rel=1e-11, abs=1e-9)


@pytest.mark.math
@pytest.mark.parametrize("case, which", CASE_PARAMETERS)
def test_evidence_equals_run_length_recursion(case, which):
    likelihood, predictive = CASES[case]
    params = PARAMETERS[case][which]
    x = series(case, 160, seed=10 + which)
    expected = run_length_log_evidence(x, 30.0, predictive(**params))
    got = online_log_evidence(x, likelihood, 30.0, **params)
    assert got.item() == pytest.approx(expected, rel=1e-11, abs=1e-9)


@pytest.mark.math
@pytest.mark.parametrize("case, which", CASE_PARAMETERS)
def test_gradient_matches_finite_differences(case, which):
    likelihood, _ = CASES[case]
    names = list(PARAMETERS[case][which])
    x = torch.as_tensor(series(case, 30, seed=3), dtype=torch.float64)

    def evidence(lam, *values):
        return online_log_evidence(x, likelihood, lam, **dict(zip(names, values)))

    inputs = [torch.tensor(6.0, dtype=torch.float64, requires_grad=True)] + [
        torch.tensor(float(v), dtype=torch.float64, requires_grad=True)
        for v in PARAMETERS[case][which].values()
    ]
    assert torch.autograd.gradcheck(evidence, inputs, eps=1e-6, atol=1e-5, rtol=1e-6)


@pytest.mark.math
@pytest.mark.parametrize(
    "likelihood, params, expected",
    [
        # alpha, beta -> inf with alpha / beta = 1 / 0.7 fixes the precision;
        # kappa -> inf fixes the mean: every point is N(1.3, 0.7).
        (
            online_likelihoods.StudentT,
            dict(alpha=1e12, beta=0.7e12, kappa=1e12, mu=1.3),
            lambda x: stats.norm.logpdf(x, 1.3, math.sqrt(0.7)).sum(),
        ),
        (
            online_likelihoods.NormalKnownVariance,
            dict(variance=0.7, mu=1.3, prior_variance=1e-12),
            lambda x: stats.norm.logpdf(x, 1.3, math.sqrt(0.7)).sum(),
        ),
        # alpha, beta -> inf with alpha / beta = 4 fixes the rate.
        (
            online_likelihoods.Poisson,
            dict(alpha=4e12, beta=1e12),
            lambda x: stats.poisson.logpmf(x, 4.0).sum(),
        ),
    ],
    ids=["student_t", "normal_known_variance", "poisson"],
)
def test_evidence_reaches_the_known_parameter_limit(likelihood, params, expected):
    """With the prior collapsed onto one value, every segment has the same
    i.i.d. distribution, the segmentation no longer matters, and the evidence
    is the plain log likelihood: whatever the hazard. Large hyperparameters
    are where a direct lgamma difference loses all its digits."""
    case = "poisson" if likelihood is online_likelihoods.Poisson else "student_t"
    x = series(case, 200, seed=9)
    got = online_log_evidence(x, likelihood, 15.0, **params)
    assert got.item() == pytest.approx(expected(x), rel=1e-9)


# --- behavior -------------------------------------------------------------

OFFLINE = {
    "student_t": lambda p: offline_likelihoods.StudentT(
        alpha0=p["alpha"], beta0=p["beta"], kappa0=p["kappa"], mu0=p["mu"]
    ),
    "normal_known_variance": lambda p: offline_likelihoods.NormalKnownVariance(
        variance=p["variance"], mu0=p["mu"], prior_variance=p["prior_variance"]
    ),
    "poisson": lambda p: offline_likelihoods.Poisson(
        alpha0=p["alpha"], beta0=p["beta"]
    ),
}


@pytest.mark.behavior
@pytest.mark.parametrize("case", CASES)
def test_evidence_equals_offline_evidence_under_geometric_prior(case):
    """With H = 1/lam the online prior is a geometric segment length with
    p = H for every segment but the last, which only has to survive, as in
    Fearnhead's recursion; the offline detector then gives the same Q[0]."""
    likelihood, _ = CASES[case]
    params = PARAMETERS[case][1]
    x = series(case, 90, seed=4)
    lam = 25.0
    p = 1.0 / lam

    def log_geometric(length):  # float64 (``geometric_prior`` is float32)
        return (length - 1) * math.log1p(-p) + math.log(p)

    Q, _, _ = offline_changepoint_detection(
        torch.as_tensor(x, dtype=torch.float64), log_geometric, OFFLINE[case](params)
    )
    got = online_log_evidence(x, likelihood, lam, **params)
    assert got.item() == pytest.approx(Q[0].item(), rel=1e-11, abs=1e-9)


@pytest.mark.behavior
def test_evidence_is_float64_scalar_with_class_defaults():
    x = series("student_t", 40, seed=0)
    evidence = online_log_evidence(x, online_likelihoods.StudentT)
    assert evidence.shape == () and evidence.dtype == torch.float64
    explicit = online_log_evidence(
        x, online_likelihoods.StudentT, 100.0, alpha=0.1, beta=0.1, kappa=1.0, mu=0.0
    )
    assert evidence.item() == explicit.item()


@pytest.mark.behavior
@pytest.mark.parametrize("offset", [1e4, 1e8])
def test_evidence_is_translation_equivariant_at_large_offsets(offset):
    x = series("student_t", 120, seed=5)
    params = PARAMETERS["student_t"][1]
    base = online_log_evidence(x, online_likelihoods.StudentT, 20.0, **params)
    moved = online_log_evidence(
        x + offset,
        online_likelihoods.StudentT,
        20.0,
        **{**params, "mu": params["mu"] + offset},
    )
    assert moved.item() == pytest.approx(base.item(), rel=1e-9)


@pytest.mark.behavior
@pytest.mark.parametrize(
    "call, error",
    [
        (
            lambda x: online_log_evidence(x, online_likelihoods.StudentT, 0.5),
            ValueError,
        ),
        (
            lambda x: online_log_evidence(x, online_likelihoods.StudentT, math.nan),
            ValueError,
        ),
        (
            lambda x: online_log_evidence(x, online_likelihoods.StudentT, beta=0.0),
            ValueError,
        ),
        (
            lambda x: online_log_evidence(x, online_likelihoods.StudentT, mu=math.inf),
            ValueError,
        ),
        (
            lambda x: online_log_evidence(x, online_likelihoods.StudentT, gamma=1.0),
            TypeError,
        ),
        (lambda x: online_log_evidence(x, online_likelihoods.MultivariateT), TypeError),
        (lambda x: online_log_evidence(x, online_likelihoods.StudentT()), TypeError),
        (
            lambda x: online_log_evidence(x[:, None], online_likelihoods.StudentT),
            ValueError,
        ),
        (lambda x: online_log_evidence(x[:0], online_likelihoods.StudentT), ValueError),
        (
            lambda x: online_log_evidence(
                np.append(x, np.nan), online_likelihoods.StudentT
            ),
            ValueError,
        ),
        (
            lambda x: online_log_evidence(x + 0.5, online_likelihoods.Poisson),
            ValueError,
        ),
        (
            lambda x: online_log_evidence(x - 9.0, online_likelihoods.Poisson),
            ValueError,
        ),
        (
            lambda x: fit_online_hyperparameters(x, online_likelihoods.StudentT, 1.0),
            ValueError,
        ),
        (
            lambda x: fit_online_hyperparameters(
                x, online_likelihoods.StudentT, fixed=("nu",)
            ),
            ValueError,
        ),
        (
            lambda x: fit_online_hyperparameters(
                x, online_likelihoods.Poisson, fixed=("lam", "alpha", "beta")
            ),
            ValueError,
        ),
        (
            lambda x: fit_online_hyperparameters(
                x, online_likelihoods.StudentT, max_iter=0
            ),
            ValueError,
        ),
    ],
)
def test_invalid_input_is_rejected(call, error):
    x = series("poisson", 20, seed=0).astype(np.float64)
    with pytest.raises(error):
        call(x)


@pytest.mark.behavior
def test_evidence_on_mps_is_computed_on_the_cpu():
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    x = series("student_t", 50, seed=6)
    on_mps = online_log_evidence(x, online_likelihoods.StudentT, device="mps")
    on_cpu = online_log_evidence(x, online_likelihoods.StudentT, device="cpu")
    assert on_mps.device.type == "cpu" and on_mps.dtype == torch.float64
    assert on_mps.item() == on_cpu.item()
    fit = fit_online_hyperparameters(
        x, online_likelihoods.StudentT, device="mps", max_iter=3
    )
    assert math.isfinite(fit.log_evidence)


@pytest.mark.behavior
@pytest.mark.parametrize("case", CASES)
def test_fit_improves_the_evidence_and_plugs_into_the_detector(case):
    likelihood, _ = CASES[case]
    x = series(case, 150, seed=7)
    fit = fit_online_hyperparameters(x, likelihood)
    assert isinstance(fit, OnlineFit) and fit.likelihood is likelihood
    assert fit.converged
    assert fit.log_evidence > fit.initial_log_evidence
    assert isinstance(fit.lam, float) and fit.lam > 1
    reported = online_log_evidence(x, likelihood, fit.lam, **fit.hyperparameters)
    assert reported.item() == pytest.approx(fit.log_evidence, rel=1e-12)
    R, _ = online_changepoint_detection(
        torch.as_tensor(x, dtype=torch.float32), fit.hazard, fit.make_likelihood("cpu")
    )
    assert any(abs(c - 75) <= 2 for c in get_map_changepoints(R).tolist())


@pytest.mark.behavior
def test_fixed_parameters_keep_their_starting_values():
    x = series("normal_known_variance", 120, seed=8)
    fit = fit_online_hyperparameters(
        x,
        online_likelihoods.NormalKnownVariance,
        lam=40.0,
        fixed=("lam", "variance"),
        variance=0.36,
    )
    assert fit.lam == 40.0 and fit.hyperparameters["variance"] == 0.36
    assert fit.hyperparameters["prior_variance"] != 1.0


@pytest.mark.behavior
def test_fit_returns_the_best_finite_point_when_the_evidence_is_unbounded():
    """Exactly repeated values make a continuous model's evidence grow
    without bound as the prior variance shrinks."""
    x = np.repeat([0.0, 3.0, 1.0], 20)
    with pytest.warns(RuntimeWarning, match="float32 likelihood classes"):
        fit = fit_online_hyperparameters(x, online_likelihoods.StudentT, max_iter=50)
    assert math.isfinite(fit.log_evidence)
    assert fit.log_evidence >= fit.initial_log_evidence
    assert not fit.converged


def sample_student_t_model(seed, T, lam, alpha, beta, kappa, mu):
    """Draw from the online model: a changepoint after each observation with
    probability 1/lam, and per segment a precision tau ~ Gamma(alpha, beta),
    a mean ~ N(mu, 1/(kappa tau)), observations ~ N(mean, 1/tau)."""
    rng = np.random.default_rng(seed)
    x = []
    while len(x) < T:
        tau = rng.gamma(alpha, 1 / beta)
        mean = rng.normal(mu, 1 / math.sqrt(kappa * tau))
        while True:
            x.append(rng.normal(mean, 1 / math.sqrt(tau)))
            if len(x) >= T or rng.random() < 1 / lam:
                break
    return np.array(x)


@pytest.mark.behavior
def test_fit_recovers_the_generating_hyperparameters_over_seeds():
    """Over 20 series of 400 points (about 10 segments each) drawn from the
    model, the fit reaches at least the evidence of the true values every
    time, and lands within a factor of 2 of the true expected run length
    and prior mean precision (alpha / beta) in most of them."""
    true = dict(alpha=2.0, beta=1.0, kappa=0.05, mu=0.0)
    lam = 40.0
    lam_close = precision_close = 0
    for seed in range(20):
        x = sample_student_t_model(seed, 400, lam, **true)
        fit = fit_online_hyperparameters(x, online_likelihoods.StudentT)
        at_truth = online_log_evidence(x, online_likelihoods.StudentT, lam, **true)
        assert fit.log_evidence >= at_truth.item()
        lam_close += abs(math.log(fit.lam / lam)) < math.log(2)
        precision = fit.hyperparameters["alpha"] / fit.hyperparameters["beta"]
        precision_close += abs(math.log(precision / 2.0)) < math.log(2)
    assert lam_close >= 17
    assert precision_close >= 17


@pytest.mark.behavior
def test_fitted_hazard_is_the_constant_hazard():
    fit = OnlineFit(
        online_likelihoods.Poisson, 12.5, {"alpha": 2.0, "beta": 0.5}, 0.0, 0.0, 1, True
    )
    assert fit.hazard.func.__name__ == "constant_hazard"
    assert torch.allclose(fit.hazard(torch.arange(3.0)), torch.full((3,), 0.08))
    model = fit.make_likelihood("cpu")
    assert isinstance(model, online_likelihoods.Poisson)
    assert (model.alpha0, model.beta0) == (2.0, 0.5)


def class_log_evidence(x, lam, likelihood):
    """Adams & MacKay with the library's own float32 online class: the sum
    of the log normalizers, accumulated in float64."""
    H = 1.0 / lam
    log_R = np.array([0.0])
    total = 0.0
    for value in x:
        value = torch.tensor(float(value))
        joint = log_R + likelihood.pdf(value).double().numpy()
        step = logsumexp(joint)
        total += step
        log_R = np.concatenate([[math.log(H)], joint - step + math.log1p(-H)])
        likelihood.update_theta(value)
    return total


@pytest.mark.behavior
@pytest.mark.parametrize("case, which", CASE_PARAMETERS)
def test_evidence_matches_the_online_likelihood_classes(case, which):
    """The closed forms here and the stateful classes are two copies of the
    same model; this keeps them from drifting apart (to float32 accuracy)."""
    likelihood, _ = CASES[case]
    params = PARAMETERS[case][which]
    x = series(case, 120, seed=20 + which)
    expected = class_log_evidence(x, 30.0, likelihood(**params, device="cpu"))
    got = online_log_evidence(x, likelihood, 30.0, **params)
    assert got.item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.behavior
@pytest.mark.parametrize("case", ["student_t", "poisson"])
def test_fitted_values_are_usable_by_the_float32_classes(case):
    """Unbounded, the fit drifts towards the known-variance (known-rate)
    limit on homogeneous data, alpha near 1e9 and beyond, where the float32
    classes compute garbage. With the default max_shape the fitted model is
    the one the classes run."""
    likelihood, _ = CASES[case]
    rng = np.random.default_rng(30)
    x = rng.poisson(4.0, 300) if case == "poisson" else rng.normal(0.0, 1.0, 300)
    fit = fit_online_hyperparameters(x, likelihood)
    assert fit.hyperparameters["alpha"] <= 100.0
    detected = class_log_evidence(x, fit.lam, fit.make_likelihood("cpu"))
    assert detected == pytest.approx(fit.log_evidence, rel=1e-5)


@pytest.mark.math
@pytest.mark.parametrize("scale, noise", [(1e6, 0.01), (1e7, 0.1)])
def test_evidence_is_accurate_when_levels_dwarf_the_noise(scale, noise):
    """Levels 0, scale, 0 with small noise: prefix-sum differences lose the
    within-segment variance here; the sequential NumPy reference does not."""
    rng = np.random.default_rng(31)
    x = np.concatenate([np.zeros(15), np.full(15, scale), np.zeros(15)])
    x = x + rng.normal(0, noise, 45)
    params = dict(alpha=2.0, beta=noise**2, kappa=1e-12, mu=scale / 2)
    expected = run_length_log_evidence(x, 10.0, StudentTPredictive(**params))
    got = online_log_evidence(x, online_likelihoods.StudentT, 10.0, **params)
    assert got.item() == pytest.approx(expected, rel=1e-9)


@pytest.mark.behavior
@pytest.mark.parametrize("case", ["student_t", "poisson"])
def test_gradient_is_finite_for_tiny_shape(case):
    likelihood, _ = CASES[case]
    alpha = torch.tensor(1e-25, dtype=torch.float64, requires_grad=True)
    online_log_evidence(series(case, 20, seed=0), likelihood, alpha=alpha).backward()
    assert bool(torch.isfinite(alpha.grad))


@pytest.mark.behavior
def test_fit_argument_edge_cases():
    x = series("poisson", 60, seed=1)
    fit = fit_online_hyperparameters(
        x, online_likelihoods.Poisson, max_iter=np.int64(3)
    )
    assert fit.iterations <= 3
    for lam in (1.0, math.inf):
        fit = fit_online_hyperparameters(
            x, online_likelihoods.Poisson, lam, fixed=("lam",), max_iter=5
        )
        assert fit.lam == lam and math.isfinite(fit.log_evidence)
    with pytest.raises(ValueError):
        fit_online_hyperparameters(x, online_likelihoods.Poisson, max_iter=True)
    for bad in (0.0, math.inf):
        with pytest.raises(ValueError, match="max_shape"):
            fit_online_hyperparameters(x, online_likelihoods.Poisson, max_shape=bad)
    with pytest.raises(ValueError, match="string"):
        fit_online_hyperparameters(x, online_likelihoods.Poisson, fixed="lam")
    with pytest.raises(ValueError):
        fit_online_hyperparameters(x, online_likelihoods.Poisson, alpha=200.0)
