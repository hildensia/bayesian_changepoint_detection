# Usage

Run the examples on this page in order. Later ones reuse names from earlier
ones. They import the library as `bcpd`.

## Online detection

After each observation, the online detector updates the probability of every
*run length*. The run length is the number of observations since the last
change.

```python
from functools import partial

import torch

import bayesian_changepoint_detection as bcpd

# 150 points. The mean moves to 3 at index 50 and back to 0 at index 100.
torch.manual_seed(42)
data = torch.cat([torch.randn(50), torch.randn(50) + 3, torch.randn(50)])

hazard = partial(bcpd.constant_hazard, 250)  # expect a change about every 250 points
likelihood = bcpd.online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)

R, map_run_lengths = bcpd.online_changepoint_detection(data, hazard, likelihood)
```

`R[r, t]` is the probability that the run length is `r` after `t` observations.
`map_run_lengths` holds the most probable run length after each point.

Create a new likelihood object for every run. It accumulates state, so you
cannot use it twice.

### Read changepoints from `R`

You have three ways to get changepoints:

```python
# 1. Follow the most probable run length, and merge starts closer than 10 points.
print(bcpd.get_map_changepoints(R, min_separation=10))  # tensor([ 50, 100])

# 2. probs[t] is the probability that a segment started at t, computed 10
# observations later. Skip position 0, which always starts a segment.
probs = bcpd.changepoint_probabilities(R, lag=10)
print(torch.where(probs[1:] > 0.5)[0] + 1)  # tensor([ 50, 100])

# 3. Find the single most probable segmentation of the whole series.
likelihood = bcpd.online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)
_, starts = bcpd.viterbi_changepoints(data, hazard, likelihood)
print(starts)  # tensor([ 50, 100])
```

Of these three, use `viterbi_changepoints` for a finished series.
`get_map_changepoints` reports what was known as the data arrived, so it
[scores lower on real series](performance.md#accuracy-on-real-series). The offline
detector scores best.

!!! warning "Do not threshold `R[0, :]`"

    With a constant hazard, `R[0, t]` equals the hazard at every step, whatever
    the data say. The evidence for a change at `t` appears later, at run length
    `k` in column `t + k`. `changepoint_probabilities` reads it from there.

## Streaming

`online_changepoint_detection` needs the whole series and stores a
`(T + 1) x (T + 1)` matrix. For a stream, use `OnlineChangepointDetector`. It
takes one observation at a time and keeps only the current probabilities.

```python
likelihood = bcpd.online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)
detector = bcpd.OnlineChangepointDetector(hazard, likelihood, max_run_length=500)

starts = []
for x in data:  # any iterable, such as a socket or a file
    detector.update(x)
    # The probability that a segment started 10 observations ago.
    if detector.t > 10 and detector.changepoint_probability(lag=10) > 0.5:
        starts.append(detector.t - 10)
print(starts)  # [50, 100]
```

`max_run_length` bounds the memory and the time per observation. The detector
drops longer run lengths, so set the bound above your longest expected segment.
Without `max_run_length`, the results match `online_changepoint_detection`.

`detector.update_many(series)` processes several observations in one call and
returns the most probable run length after each.

## Rust backend (experimental)

Both online detectors can run in a compiled extension module instead of
PyTorch. Ask for it with `backend="rust"`. The default is `backend="torch"`, and
neither backend falls back to the other. The two offline functions take the same
argument, and [Offline detection](#on-the-rust-backend) describes it.

The module is part of the package after 1.3.1, and no release has it yet.
Until one does, [install from source](installation.md#install-from-source).

```python
def prior():
    return bcpd.online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)


R_rust, _ = bcpd.online_changepoint_detection(data, hazard, prior(), backend="rust")
print(bcpd.get_map_changepoints(R_rust, min_separation=10))  # tensor([ 50, 100])

detector = bcpd.OnlineChangepointDetector(
    hazard, prior(), max_run_length=500, backend="rust"
)
map_run_lengths = detector.update_many(data)  # or detector.update(x), as above
```

The results are CPU tensors with the types and shapes of the PyTorch ones, so
`get_map_changepoints` and `changepoint_probabilities` accept them. The extension
supports `functools.partial(constant_hazard, lam)` with
`online_likelihoods.StudentT`, `online_likelihoods.NormalKnownVariance`,
`online_likelihoods.Poisson`, or `online_likelihoods.MultivariateT`. Anything
else raises `ValueError`.

On a 2-core Intel laptop with one thread, the Rust backend took 1/5 to 1/21 of
the time of PyTorch, depending on the likelihood and the series length.
[Performance](performance.md#rust-backend-against-torch) has the table.

The backends differ in these ways:

- Probabilities differ by float32 rounding, which grows with the run length. The
  largest difference is 9.5e-6 on a benchmark series of 1,000 points and 7.2e-5
  on one of 5,000. There, Rust is within 2.3e-5 of a float64 recursion, and
  PyTorch is within 7.2e-5.
- Rust rejects a prior with `alpha`, `beta`, or `kappa` that is not positive and
  finite, or with a `mu` that is not finite. PyTorch does not check the prior. It
  raises `ValueError` at the first observation whose densities are not finite.
- For `MultivariateT`, Rust also rejects `dof0` at or below `dims - 1` and a
  `scale_inv0` that is not positive definite, with `ValueError`. PyTorch adds
  jitter to such a matrix and runs, or raises `LinAlgError` at the first
  observation. Rust updates a Cholesky factor per run length, so it adds no
  jitter and raises no `LinAlgError` later in the series. PyTorch factors the
  matrix at every step and can do both.
- For `NormalKnownVariance` and `Poisson`, Rust rejects a parameter that is not
  finite. For `NormalKnownVariance` it also rejects a `variance` or a
  `prior_variance` whose reciprocal is outside float32, such as `1e-60` or
  `1e60`. The classes reject only a parameter that is not positive.
- For `Poisson`, Rust computes the density in float64 and rounds the result.
  PyTorch computes it in float32, where two `lgamma` terms cancel. On a stream
  of counts with `max_run_length=300`, Rust is within 1.6e-5 of a float64
  recursion and PyTorch within 2.1e-4. The backends differ by up to 8.2e-4 on a
  benchmark series of 5,000 counts.
- For `Poisson`, the error for a value that is not a count names its position.
  PyTorch rounds the value to float32 before it checks, so it accepts
  `16777216.5`, and Rust rejects it.
- With `MultivariateT` and `max_run_length`, Rust allocates the state of up to
  65,536 run lengths when you create the detector, and raises `MemoryError` if
  it does not fit. At 100 dimensions that is 1.3 GB.
- Rust reads the likelihood and does not update it. The posterior parameters stay
  in the extension.
- A streaming detector on Rust reads the hazard and the prior when you create it.
  You cannot pickle or deep-copy it. While one thread updates it, any use from
  another thread raises `RuntimeError`.

Both backends run the recursion on logarithms, so an outlier whose densities are
below the float32 range keeps a correct posterior. Up to 1.3.1, PyTorch multiplied
probabilities and returned zeros or a wrong posterior there. Both backends raise
`ValueError` when no run length keeps a positive probability. There are two
causes. One is an observation whose squared distance to the mean, divided by
`beta`, overflows float32 for every run length. With `beta=0.1` that distance is
about 1e19, and a smaller `beta` lowers it. The other is `lam=inf` once the
stream is longer than `max_run_length`.

## Offline detection

The offline detector uses the data on both sides of each position.

```python
prior = partial(bcpd.const_prior, p=1 / (len(data) + 1))  # flat over segment lengths
likelihood = bcpd.offline_likelihoods.StudentT()
Q, P, log_probs = bcpd.offline_changepoint_detection(data, prior, likelihood)

probs = torch.exp(log_probs).sum(0)  # probs[t] = P(a segment ends at t)
print(torch.where(probs > 0.5)[0])  # tensor([49, 99])
```

`log_probs[j, t]` is the log probability that changepoint number `j` is at `t`.
The sum over `j` gives the probability of any changepoint at `t`. `Q` and `P` are
intermediate tables, which the [API reference](api/detectors.md) describes.

### Only the probability at each position

If `probs` is all you need, `offline_changepoint_marginals` returns its log
directly. It is the same posterior, computed without the tables `P` and
`log_probs`. It needs about a tenth of the [memory](devices.md#memory). Above
8,192 points, its memory is proportional to `T`, not to `T²`. Its
[time](performance.md#offline-probability-at-each-position-only) no longer
depends on how many changes the data hold.

```python
likelihood = bcpd.offline_likelihoods.StudentT()
log_marginals = bcpd.offline_changepoint_marginals(data, prior, likelihood)

print(torch.where(log_marginals.exp() > 0.5)[0])  # tensor([49, 99])
print(torch.allclose(log_marginals.exp(), probs, atol=1e-9))  # True
```

Use `offline_changepoint_detection` when you need `Q`, `P`, or the position of
changepoint number `j`.

### On the Rust backend

Both offline functions take `backend="rust"` (experimental).
[Rust backend](#rust-backend-experimental) says which install has it.

```python
likelihood = bcpd.offline_likelihoods.StudentT()
Q_rust, P_rust, log_probs_rust = bcpd.offline_changepoint_detection(
    data, prior, likelihood, backend="rust"
)
log_marginals_rust = bcpd.offline_changepoint_marginals(
    data, prior, likelihood, backend="rust"
)

print(torch.allclose(log_marginals_rust, log_marginals, atol=1e-9))  # True
```

The results are float64 CPU tensors with the shapes of the PyTorch ones. The
extension supports every class of `offline_likelihoods`, on data of shape `[T]`
or `[T, D]`, with any prior function, which the library calls once per segment
length. A subclass of a likelihood or a device other than the CPU raises
`ValueError`.

On a 2-core Intel laptop with one thread, the Rust backend took 1/7 of the time
of PyTorch for the tables of 1,000 points and 1/5 for 2,000 points. For the
marginals, it took 1/6 and 1/4. The
[measurements](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-29-intel-i5-5257u-rust-backend-offline.md)
say how. With `MultivariateT` on 5 dimensions and 1,000 points it took 1/10 of
the time for the tables and 1/7 for the marginals
([measurements](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-30-intel-i5-5257u-rust-backend-offline-multivariate.md)).
With `NormalKnownVariance` on 1,000 points it took 1/6 of the time for the
tables and 1/7 for the marginals, and with `Poisson` 1/5 and 1/4
([measurements](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-31-intel-i5-5257u-rust-backend-offline-scalar.md)).
On 5 dimensions and 1,000 points, it took 1/5 of the time for the tables
and 1/3 for the marginals with `IndependentFeaturesLikelihood`, and
1/7 and 1/4 with `FullCovarianceLikelihood`. With `StudentT`
on 5 dimensions it took 1/5 and 1/3
([measurements](https://github.com/hildensia/bayesian_changepoint_detection/blob/master/benchmarks/results/2026-12-31-intel-i5-5257u-rust-backend-offline-dimensions.md)).

The backends differ in these ways:

- Log values differ by rounding. The largest difference is 2.6e-11 on a
  benchmark series of 2,000 points, where the log evidence is -2,883. The same
  entries of the table are finite on both backends, including those below
  `exp(-745)`, the smallest float64.
- On a series with level shifts of 300 standard deviations, the log values differ
  by 9.2e-9. Both backends take the segment sums from prefix sums, which lose
  digits on such a series. Against exact sums, the segment log likelihoods of
  both backends are off by up to 1.6e-8 there.
- For `StudentT`, Rust rejects a prior with `alpha0`, `beta0`, or `kappa0` that
  is not positive and finite, or with a `mu0` that is not finite. It also rejects a
  prior function that returns NaN, and a series whose squared distances to its
  mean overflow float64. PyTorch does not check these inputs. Depending on the
  input it raises `ValueError: math domain error` or returns NaN, `inf`, or
  `-inf`, which reads as a probability of 0.
- With `MultivariateT`, the two differences above are 1.4e-11, on 1,000 points
  of 5 dimensions, and 1.9e-8. Only PyTorch takes prefix sums for this model.
- With `MultivariateT`, PyTorch takes the scatter matrix of a segment as a
  difference of prefix sums. When rounding makes that difference indefinite,
  PyTorch replaces it with the nearest positive semi-definite matrix. Rust adds
  one term of rank one per observation, so its matrix stays positive definite.
  On three series with a regime at 1e8 next to one at 0, the segment log
  likelihoods of PyTorch are off by 30 to 51 nats against exact arithmetic, and
  those of Rust by at most 3.9e-8, which is 4.4e-11 of their value.
- For `MultivariateT`, Rust also rejects a `dof0` at or below `dims - 1` and a
  `Psi0` that is not symmetric and positive definite. It takes a `mu0` of one
  value or of `dims` values and a `Psi0` of shape `[dims, dims]`, where PyTorch
  broadcasts other shapes.
- With `NormalKnownVariance` the first two differences are 2.0e-11, on 2,000
  points, and 1.1e-8. With `Poisson` the first is 4.4e-11, on 2,000 counts.
- For `NormalKnownVariance`, Rust rejects a `variance` or a `prior_variance` that
  is infinite, a `prior_variance` whose product with the number of observations
  is infinite, and a `mu0` that is not finite. PyTorch accepts them and returns
  NaN or `-inf` for the segments they affect.
- For `Poisson`, Rust rejects an `alpha0` or a `beta0` that is infinite, and an
  `alpha0` so large that `alpha0 log(1 + T / beta0)` is infinite. PyTorch returns
  NaN for an infinite prior. From an `alpha0` of about 2.6e305 its
  `lgamma(alpha0)` raises `OverflowError`, where Rust returns finite values.
- For `Poisson`, Rust rejects counts that sum to 2^53 or more, because float64
  does not hold every integer from there. PyTorch accepts them. Both backends
  reject a value that is not a count, and the error of Rust names its position.
- For `Poisson` with a large `alpha0`, the formula subtracts large terms that
  nearly cancel. Rust takes those differences without the cancellation. With
  `alpha0 = 1e6`, the segment log likelihoods of Rust are within 9.5e-13 of
  60-digit arithmetic, and those of PyTorch within 3.0e-9.
- `StudentT`, `NormalKnownVariance`, and `Poisson` sum the log marginals of the
  dimensions of `[T, D]` data on both backends, with one prior for every
  dimension. Rust rejects an `mu0` that is a tensor of `D` values, which PyTorch
  broadcasts. For `Poisson`, the limit of 2^53 holds for the counts of
  each dimension.
- With `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`, the first
  two differences are 6.9e-11, on 1,000 points of 5 dimensions, and 7.1e-7.
  PyTorch takes the scatter of a segment as a difference of prefix sums. Rust adds
  one non-negative term per observation, relative to the first observation of the
  segment. On the series with level shifts, the segment log likelihoods of Rust
  are within 3.9e-14 of exact arithmetic and those of PyTorch within 2.9e-7. On
  three series with a regime at 1e8 next to one at 0, those of Rust are within
  4.5e-13, and those of PyTorch are off by 19 to 130 nats on the two with noise.
- For these two models, Rust rejects a series whose squares overflow float64.
  PyTorch returns `-inf` for every segment.
- Rust rejects data of shape `[T, 0]`. In PyTorch, the three models that sum over
  dimensions give such data a log likelihood of 0.
- Rust raises `MemoryError` when its transition matrix of `4 n^2` bytes does not
  fit, where PyTorch raises `RuntimeError` for a table that does not fit.
- Rust raises `ValueError` for a finite `truncate` and for data that require a
  gradient. It does not move an MPS request to the CPU.
- Rust reads the likelihood and caches no statistics on it.
- `offline_changepoint_marginals` on Rust needs memory proportional to `T` at
  every length.

## Index conventions

The detectors report the same change one index apart:

- Online functions return the **first point of the new segment**, here 50.
- The offline detector returns the **last point of the old segment**, here 49.

Add 1 to an offline position to get the online one.

## Direction and size of each change

`segment_statistics` takes the segment starts and returns the mean and standard
deviation of each segment, the change in mean, and a Welch z-score.

```python
stats = bcpd.segment_statistics(data, bcpd.get_map_changepoints(R, min_separation=10))
print(stats.means.tolist())  # about [0.096, 3.173, -0.165]
print(stats.mean_changes.tolist())  # about [3.078, -3.339], up and then down
```

Pass offline positions as `positions + 1`. The z-score overstates significance
because the changepoints come from the same data.

## Multivariate data

Pass a `[T, d]` tensor, with one row per observation, and a multivariate
likelihood.

```python
dims = 3
mv_data = torch.cat([
    torch.randn(50, dims),
    torch.randn(50, dims) + torch.tensor([2.0, -1.0, 1.0]),
    torch.randn(50, dims),
])

R, _ = bcpd.online_changepoint_detection(
    mv_data, hazard, bcpd.online_likelihoods.MultivariateT(dims=dims)
)
print(bcpd.get_map_changepoints(R, min_separation=10))  # tensor([ 48, 100])
```

The first start is two points early on this series. `changepoint_probabilities`
shows how the probability spreads over the neighboring positions.

The detectors reject data that is empty, complex, not finite, or of the wrong
shape.
