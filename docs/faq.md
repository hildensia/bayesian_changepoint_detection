# FAQ

## Which likelihood should I use?

Pick the one that describes your data within a segment. All of them assume
independent draws from one distribution there.

| Data | Likelihood | Online | Offline |
|---|---|---|---|
| Real values, mean or variance changes | `StudentT` | yes | yes |
| Real values, known noise, only the mean changes | `NormalKnownVariance` | yes | yes |
| Counts (integers, zero or more) | `Poisson` | yes | yes |
| Vectors, mean or covariance changes | `MultivariateT` | yes | yes |
| Vectors with independent dimensions | `IndependentFeaturesLikelihood` | no | yes |
| Vectors with zero mean, covariance changes | `FullCovarianceLikelihood` | no | yes |

The online and offline classes share names but are different classes. Name them
with their module, as in `bcpd.online_likelihoods.StudentT`.

Offline, `NormalKnownVariance` and `Poisson` also accept vectors and treat the
dimensions as independent. `FullCovarianceLikelihood` misreads a change in mean
as a change in scale, so use `MultivariateT` when the mean moves.

## Does the scale of my data matter?

Yes. The prior parameters have units, so rescaling the data changes the model.
Choose one of these fixes:

- Standardize the data. Subtract a typical level and divide by a typical
  standard deviation *within* a segment.
- Set the prior to match the data, with `mu` at the expected level and
  `beta = alpha * expected_variance`.

These are the parameters of the online `StudentT`. The offline class adds a `0`
to each name.

| Parameter | Meaning | Units |
|---|---|---|
| `mu` | Prior mean of a segment | data |
| `kappa` | Number of observations the prior mean is worth | none |
| `alpha` | Half the number of observations the prior variance is worth | none |
| `beta` | `alpha` times the expected variance | data² |

The multivariate classes take the prior covariance `C` in different forms. Both
default to `C = I`.

- Online `MultivariateT` takes `scale = inv(C) / dof`.
- Offline `MultivariateT` takes `Psi0 = dof0 * C`.

A large offset, as in timestamps or prices, does not lose precision if you pass
float64 data. A float32 value near 1e8 is already rounded to a multiple of 8.

## How do I get more or fewer changepoints?

Try these in order:

1. **Set the expected segment length.** `partial(bcpd.constant_hazard, lam)`
   expects one change every `lam` points. A larger `lam` gives fewer detections
   and a slightly longer delay. If very short segments are implausible, use
   `partial(bcpd.negative_binomial_hazard, k, p)`, whose mean length is `k / p`.
2. **Set how fast a new segment is accepted.** Small `kappa` and `alpha` let a few
   points establish a new segment. Larger values wait for more evidence.
3. **Change how you read the output.** A larger `lag` in
   `changepoint_probabilities` is more certain and later. `min_separation` in
   `get_map_changepoints` drops starts that are too close together.

Offline, the prior on segment length plays the role of the hazard.
`partial(bcpd.const_prior, p=1/(T+1))` is flat,
`partial(bcpd.geometric_prior, p=1/L)` expects length `L`, and
`negative_binomial_prior` allows a peak.

## What if my data are not normally distributed?

The detectors still run, but they can report changes that are not there:

- **Outliers** can look like a new segment. Raise `lam` or `kappa`, or take the
  logarithm of positive, skewed data such as latencies.
- **Counts** belong in `Poisson`. If they vary more than a Poisson allows, take
  the square root and use `StudentT`.
- **Proportions** usually work after a logit transform.
- **Drift and autocorrelation** show up as a series of small changes. Difference
  the data, or remove the trend first.

A change that leaves the mean and variance alone, such as a change in
autocorrelation, is not detected.

## Why are the two detectors one index apart?

The offline detector reports the last point of the old segment, and the online
one the first point of the new. See [Index conventions](usage.md#index-conventions).

## Why is it slow on my GPU?

The online detector works on small tensors, and a GPU spends more time starting
each step than computing it. See [Devices](devices.md). Versions up to 1.1.0
chose a GPU automatically. There, pass `device="cpu"` to the likelihood and to
the detector.
