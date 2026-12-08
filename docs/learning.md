# Learning the hyperparameters

The online detector needs a hazard (`constant_hazard(lam)`, the expected
segment length) and the prior hyperparameters of its likelihood (`alpha`,
`beta`, `kappa`, `mu` for `StudentT`). Turner, Saatci and Rasmussen (2009)
fit them by maximizing the log marginal likelihood of the data, which the
run-length recursion produces as a sum of one-step predictive log densities
(their eq. 3):

```text
log p(x_1:T | theta) = sum_t log p(x_t | x_1:t-1, theta)
```

`learning` provides that quantity and a fitting helper on top of it:

- `online_log_evidence(data, likelihood, lam, **hyperparameters)` returns the
  log evidence as a 0-dim float64 tensor, differentiable in `lam` and in any
  hyperparameter passed as a tensor with `requires_grad=True`;
- `fit_online_hyperparameters(data, likelihood, lam, ...)` maximizes it with
  autograd and L-BFGS and returns the fitted values as plain floats, in the
  units the existing classes take.

Both are additive: `online_changepoint_detection`, `viterbi_changepoints`,
`OnlineChangepointDetector` and the likelihood classes are unchanged, and
their outputs are the same as before.

## Example

```python
import torch
from bayesian_changepoint_detection import (
    fit_online_hyperparameters,
    online_changepoint_detection,
    online_likelihoods,
    online_log_evidence,
    viterbi_changepoints,
)

generator = torch.Generator().manual_seed(1)
train = torch.cat([torch.randn(120, generator=generator) * 0.5 + 10,
                   torch.randn(80, generator=generator) * 2 + 4])

fit = fit_online_hyperparameters(train, online_likelihoods.StudentT)
print(round(fit.lam, 1), {k: round(v, 3) for k, v in fit.hyperparameters.items()})
print(fit.initial_log_evidence < fit.log_evidence, fit.converged)  # True True

# The fitted values go straight into the detectors (one likelihood per run:
# online likelihoods are single-use).
R, map_run_lengths = online_changepoint_detection(
    train, fit.hazard, fit.make_likelihood()
)
_, changepoints = viterbi_changepoints(train, fit.hazard, fit.make_likelihood())
print(changepoints)  # tensor([120])

# Or by hand:
from functools import partial
from bayesian_changepoint_detection import constant_hazard

hazard = partial(constant_hazard, fit.lam)
likelihood = online_likelihoods.StudentT(**fit.hyperparameters)

# The evidence itself, with gradients:
alpha = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
evidence = online_log_evidence(train, online_likelihoods.StudentT, lam=50, alpha=alpha)
evidence.backward()
print(alpha.grad)
```

`fixed=("lam", "variance")` holds named values at their starting points,
for example a known noise level with `NormalKnownVariance`. Hyperparameters
left out start from the class's own defaults.

## Method

The evidence is computed by a forward recursion over the start of the last
segment. With `E[e] = log p(x[0:e])` and `E[0] = 0`,

```text
E[e] = logsumexp over s < e of ( E[s] + log w(s, e) + log M(s, e) )
```

where `M(s, e)` is the closed-form marginal likelihood of the segment
`data[s:e]` and `w(s, e)` the prior probability that a segment starts at
`s` and lasts through `e - 1`: `H` for the changepoint before it (none for
the first segment, since the recursion starts at run length 0) times
`(1 - H)^(e - 1 - s)`, with `H = 1 / lam`. Under a constant hazard every
gap between two observations is a changepoint with probability `H`
independently, so this sum over segmentations is the same quantity as the
run-length recursion's sum of one-step predictive normalizers, eq. 3, with
no run-length pruning. The tests check that equality to 1e-11.

- **Segment marginals.** `StudentT`: Normal-Gamma (Murphy 2007, eq. 95).
  `NormalKnownVariance`: Normal with the mean integrated out (Murphy 2007,
  section 2). `Poisson`: Gamma-Poisson (Gelman et al. 2013, section 2.6).
  Each equals the product of the one-step predictive densities the online
  classes evaluate. They are written so that no term cancels as the
  hyperparameters grow (`lgamma(alpha + n/2) - lgamma(alpha)` through
  Stirling's series above 20, `log1p` elsewhere): the optimizer does move
  towards the known-variance limit, where the direct difference loses every
  digit.
- **Precision.** float64 throughout. For the Gaussian models the data are
  centered and each segment's mean and sum of squares are accumulated with
  Welford's update rather than as differences of prefix sums, so offsets
  of 1e8, and segment levels 1e6 apart with noise 0.01, still give the
  evidence to 1e-9 relative. On an MPS device, which has no float64, the
  computation runs on the CPU.
- **Gradients.** Autograd through the recursion, where the paper
  propagated hand-written derivatives (its Algorithm 1). Checked against
  finite differences.
- **Optimizer.** L-BFGS with a strong-Wolfe line search on unconstrained
  coordinates: `lam = 1 + exp(u)` (the hazard stays a probability and
  `lam > 1`), `exp(u)` for positive hyperparameters, and
  `mean + std * u` for `mu`. The Gamma shape `alpha` (`StudentT`,
  `Poisson`) is also bounded by `max_shape`, 100 by default. The objective
  is the evidence per observation, so the tolerances mean the same for any
  length.
- **Why the shape bound.** On homogeneous stretches of data the evidence
  keeps rising towards the known-variance (or known-rate) limit, `alpha`
  near 1e9 and beyond. The evidence here stays exact there, but the online
  likelihood classes run in float32, and their log predictive is off by
  roughly 1e-5 nats per observation at `alpha = 100`, 1e-4 at 1 000 and
  1e-2 at 1e5 (spot checks against `scipy.stats`): unbounded fitted values
  would make the detector run a different model from the one that was
  fitted. At `alpha = 100` the Student t predictive has 200 degrees of
  freedom, close to Normal; the evidence given up by the bound was not
  measured. Very small `beta` or `kappa` (from ties, below) leave float32's
  range at the other end; the fit warns when a fitted value leaves
  `[1e-15, 1e15]`.

## What is covered

| | covered |
|---|---|
| likelihoods | univariate `StudentT`, `Poisson`, `NormalKnownVariance` |
| hazard | `constant_hazard` |
| data | one univariate series, fitted as a whole (batch, not sequentially) |

Not covered: `MultivariateT`, `negative_binomial_hazard`, refitting as a
stream arrives, and fitting several series jointly. The evidence of a
pruned recursion (`OnlineChangepointDetector(max_run_length=...)`) is not
what is computed here; the exact one is.

Limits that come with maximum evidence:

- **Local optimum.** The evidence is not concave in the hyperparameters;
  L-BFGS stops at a local maximum near the start.
- **Ties.** For the continuous likelihoods, exactly repeated values make the
  evidence unbounded (a segment of identical points has infinite density as
  its prior variance goes to 0). If the search meets a non-finite value it
  stops and returns the best finite point with `converged=False`. Quantized
  data can approach this without reaching it; check that the fitted values
  are sensible, or hold `mu` with `fixed`.
- **Evidence is not detection quality.** The fit makes the model describe
  the data better; whether it marks the changes an analyst would is a
  separate question, measured below.

## Does it help?

Measured with `benchmarks/learning.py --gain` and `benchmarks/tcpd.py`
(Apple M1, CPU, torch 2.15; results in
`benchmarks/results/2026-12-08-apple-m1-cpu-learning.json` and
`benchmarks/results/2026-12-08-tcpd.json`). In short: learning gives a
better model of the data every time, and better detection when the data
follow the model; on the real series of TCPD it makes detection *worse*.

**Synthetic data, held out.** For each of 30 seeds a training and a test
series of 500 points are drawn independently; the fit (`StudentT`, from the
library defaults) sees only the training series, and the test series is
scored. Mean ± standard deviation over seeds:

| source | settings | held-out log evidence / obs | F1 (Viterbi, margin 5) |
|---|---|---|---|
| drawn from the model | default | -2.324 ± 0.183 | 0.891 ± 0.067 |
| drawn from the model | fitted | -2.003 ± 0.114 | 0.955 ± 0.050 |
| drawn from the model | true | -1.998 ± 0.114 | 0.962 ± 0.047 |
| timing workload | default | -1.504 ± 0.028 | 0.993 ± 0.037 |
| timing workload | fitted | -1.469 ± 0.027 | 0.990 ± 0.040 |

- *Drawn from the model* (expected segment length 50, segment means spread
  around 10, variances near 2; far from the defaults): the fit beats the
  defaults on held-out evidence in 30 of 30 seeds and comes within about
  0.006 nats per observation of the true values on average (0.025 at
  worst); F1 rises in 22 seeds and falls in 1.
- *Timing workload* (four-level piecewise-constant mean, unit noise, not
  drawn from any prior): held-out evidence improves in 30 of 30 seeds;
  detection was already near perfect and stays so (F1 equal in 29 seeds,
  lower in 1).

**Real data (TCPD).** Each of the 30 univariate series is fitted on itself
(the annotations are not used), starting from TCPDBench's BOCPD defaults,
and scored against the annotators as in the [benchmark
README](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/README.md):

| method | F1 | cover |
|---|---|---|
| no changepoints | 0.668 | 0.575 |
| online, Viterbi, default (`lam = 100`, `a = b = k = 1`) | 0.694 | 0.637 |
| online, Viterbi, learned | 0.549 | 0.417 |
| online, Viterbi, learned prior, `lam = 100` held | 0.613 | 0.489 |
| online, filtered MAP run length, default | 0.571 | 0.566 |
| online, filtered MAP run length, learned | 0.410 | 0.356 |
| offline, default | 0.739 | 0.664 |

Learning lowers both scores, below the do-nothing baseline. The evidence
rises on every series, but the fitted expected segment length falls below
17 on 24 of the 30 (median 7): real series have trends, seasonality and
autocorrelation that a piecewise-constant model can only describe with
many short segments, so the model that predicts the data best is not the
segmentation an analyst would draw. Holding `lam` at 100 and learning only
the prior still scores below the defaults. Two series also run into the
ties limit above, with `beta` below 1e-9 and an evidence that jumps by
thousands of nats: `co2_canada` reports `converged=True` all the same, and
`bank` ends with `beta` near 1e-31, below what float32 can hold, so its
learned rows do not run the fitted model (the fit now warns about this).
Leaving both out does not change the picture: Viterbi F1 0.720 default,
0.567 learned, 0.636 learned prior.

**When to use it.** To get a calibrated predictive model of the data (the
held-out evidence above), to compare models by their evidence, or for data
that do look like noisy level shifts. For detection on real series, set
`lam` from the segment length you expect, as the
[FAQ](faq.md) describes, and treat fitted values as a starting point to
check, not an answer.

## What does it cost?

Measured with `benchmarks/learning.py --cost`: one fresh process per
length, a series drawn from the model, `StudentT`, Apple M1, CPU, 4
threads (torch's default there). "Evidence + gradient" is the median of 3 evaluations; "fit" is one
run of `fit_online_hyperparameters` from the defaults; "detection" is one
`online_changepoint_detection` call on the same series, for scale. Memory
is the increase of the process's peak resident set size during the fit.

| T | evidence + gradient | fit | L-BFGS iterations | peak memory increase | detection (float32) |
|---|---|---|---|---|---|
| 250 | 0.020 s | 0.28 s | 19 | 14 MiB | 0.032 s |
| 500 | 0.042 s | 0.63 s | 19 | 42 MiB | 0.063 s |
| 1 000 | 0.133 s | 2.19 s | 20 | 187 MiB | 0.117 s |
| 2 000 | 0.393 s | 9.58 s | 21 | 422 MiB | 0.304 s |
| 4 000 | 1.507 s | 39.2 s | 20 | 1 736 MiB | 0.974 s |

- **Time** is about 20 L-BFGS iterations of roughly 1.5 evaluations each.
  The per-segment statistics depend on the data only and are computed
  once per fit (0.2 s at 4 000 points; a standalone `online_log_evidence`
  call, as timed in the table, pays them every time). An evaluation splits
  about evenly between the vectorized segment
  marginals (one `O(T^2)` pass over all `T(T+1)/2` segments, bound by
  memory traffic) and the recursion (`T` sequential `logsumexp` steps),
  forward and backward alike (profiled at `T = 1000, 2000, 4000`).
- **Memory** is the autograd graph of the segment marginals: about 230
  bytes per segment, so `O(T^2)`; 1.7 GiB at 4 000 points, and about
  11 GiB at 10 000 by extrapolation (not measured).
- **Pruning.** The paper prunes run lengths with small mass. Up to a few
  thousand points the exact computation fits in memory and takes seconds,
  so this version does not prune: the evidence stays exact and the proofs
  above apply to it. For longer series, fit on a representative window of
  a few thousand points; bounding the segment length (which turns the
  memory into `O(T x max_run_length)`) is the natural extension.

## Is a GPU needed?

Not for the sizes above. This is *inferred* from the CPU measurements and
the shape of the computation; it was not measured on a GPU.

- The fit is a one-off cost of seconds (39 s at 4 000 points on a laptop
  CPU), paid before detection, not per observation.
- Half of each evaluation is the recursion: `T` sequential steps of a few
  small kernels, forward and backward. On a GPU each step costs at least a
  kernel launch (several microseconds), so that half does not get faster;
  the library's own online detector, which has the same sequential shape,
  only breaks even on a CUDA GPU near 10 000 points (see
  [Devices](devices.md)).
- The other half, the vectorized marginals, would speed up on a data-center
  GPU, but the computation is float64: consumer GPUs run float64 at 1/32 to
  1/64 of their float32 rate, and Apple's MPS has no float64 at all (the
  computation falls back to the CPU there).
- Memory, not time, is what limits the length (`O(T^2)`), and a GPU usually
  has less of it than the host.

## How it is tested

`tests/test_learning.py`. The `math` tests compare the evidence with
computations that share no code with it: a sum over all 2^(T-1)
segmentations of 8-point series, and a NumPy run-length recursion over 160
points, both scoring segments with one-step `scipy.stats` predictives
(`t`, `norm`, `nbinom`) and conjugate updates written out in the test, for
several hyperparameter sets and hazards from `lam = 1` to 250; the
known-parameter limits against plain `scipy.stats` log likelihoods;
segment levels far apart compared with the noise against the same NumPy
recursion; and autograd gradients against finite differences, on both
branches of the log-gamma ratio. Agreement is 1e-11 relative (1e-9 for
the limits and the level test). The `behavior` tests pin agreement with
the library's own float32 online classes run through the same recursion
(so the two copies of each model cannot drift apart), that fitted values
reproduce their evidence in those classes, agreement with the offline
detector's evidence under a matching geometric prior, translation
equivariance at large offsets, the contract and input checks, the CPU
fallback on MPS, and recovery of the generating hyperparameters over 20
synthetic seeds.

## References

- Turner, R., Saatci, Y., & Rasmussen, C. E. (2009). Adaptive sequential
  Bayesian change point detection. NIPS Workshop on Temporal Segmentation.
- Adams, R. P., & MacKay, D. J. (2007). Bayesian online changepoint
  detection. arXiv:0710.3742.
- Murphy, K. (2007). Conjugate Bayesian analysis of the Gaussian
  distribution.
- Gelman, A., et al. (2013). *Bayesian Data Analysis*, 3rd ed., section 2.6.
