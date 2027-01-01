# Usage

Run the examples on this page in order. Later ones reuse names from earlier ones.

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

Create a new likelihood object for every run, because it accumulates state.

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

For a finished series, the [offline detector](#offline-detection) scores best on
[real series](performance.md#accuracy-on-real-series), then `viterbi_changepoints`.
`get_map_changepoints` reports what was known as the data arrived, and scores lower.

!!! warning "Do not threshold `R[0, :]`"

    With a constant hazard, `R[0, t]` equals the hazard, whatever the data say.
    The evidence for a change at `t` appears later, at run length `k` in column
    `t + k`. `changepoint_probabilities` reads it from there.

## Streaming

For a stream, use `OnlineChangepointDetector`. It takes one observation at a time
and keeps only the current probabilities, not the whole matrix `R`.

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

Both online detectors and `viterbi_changepoints` can run in a compiled
extension module instead of PyTorch. Ask for it with `backend="rust"`. The default is `backend="torch"`, and
neither backend falls back to the other.
[`backend="auto"`](#let-the-library-choose-the-backend) chooses between them.
The offline functions take [the same argument](#on-the-rust-backend).

The first release with the module is 1.4.0. Until it is on PyPI,
[install from source](installation.md#install-from-source).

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
supports `bcpd.online_likelihoods.StudentT`,
`bcpd.online_likelihoods.NormalKnownVariance`, `bcpd.online_likelihoods.Poisson`,
and `bcpd.online_likelihoods.MultivariateT`. Any other likelihood raises
`ValueError`.

`viterbi_changepoints` takes `backend="rust"` too, with the same likelihoods:

```python
_, starts_rust = bcpd.viterbi_changepoints(data, hazard, prior(), backend="rust")
print(starts_rust)  # tensor([ 50, 100])
```

Rust keeps the scores of the paths in float64, and PyTorch in float32. On the
benchmark series both return the same path, and Rust took
[1/27 of the time of PyTorch on 1,000 points and 1/9 on 5,000](performance.md#rust-backend-against-pytorch).
The [API reference](api/detectors.md#bayesian_changepoint_detection.bayesian_models.viterbi_changepoints)
lists the differences.

The hazard can be any function. Rust reads `partial(bcpd.constant_hazard, lam)`
as the number `lam`. It calls any other hazard function in Python, on all the
run lengths at once, and runs the recursion on the table of its values:

- `online_changepoint_detection` calls the function once, on the run lengths
  `0` to `T - 1`.
- `OnlineChangepointDetector` calls it on the run lengths `0` to `1023` when you
  create it. When the stream reaches the end of the table, it calls the function
  again on at least twice as many run lengths, always from 0. With
  `max_run_length` the table ends at that run length.

PyTorch calls the function before every observation. The two backends agree for
a function whose value at a run length depends on nothing else. A function that
depends on the number of run lengths in the call, or on when it is called, gives
other results on Rust. The value of `bcpd.negative_binomial_hazard` at a run
length depends on nothing else, so the backends agree with it. The function must
also accept run lengths beyond the ones the stream reaches, up to the end of the
table.

On a 2-core Intel laptop with one thread, the Rust backend took
[1/6 to 1/21 of the time of PyTorch](performance.md#rust-backend-against-pytorch),
depending on the likelihood and the series length.

The backends differ in these ways. The
[API reference](api/detectors.md#bayesian_changepoint_detection.bayesian_models.online_changepoint_detection)
has the full list of priors that Rust rejects.

- Probabilities differ by float32 rounding: by up to 7.2e-5 with `StudentT` on a
  benchmark series of 5,000 points, and by up to 8.2e-4 with `Poisson` on one of
  5,000 counts. For both, Rust is closer to a float64 recursion than PyTorch.
- Rust raises `ValueError` for an invalid prior before the first observation.
  PyTorch may run with one, or fail during the series.
- `Poisson` on Rust rejects a value such as `16777216.5`. PyTorch rounds it to
  float32 before it checks that it is a count, and accepts it.
- With `MultivariateT` and `max_run_length`, Rust allocates the state of up to
  65,536 run lengths when you create the detector, and raises `MemoryError` if
  it does not fit. At 100 dimensions that is 1.3 GB.
- Rust reads the likelihood and does not update it. The posterior parameters stay
  in the extension.
- Rust raises `ValueError` for a hazard outside `[0, 1]` or NaN, and names the run
  length. The batch function raises before it processes any observation. The
  streaming detector raises at the update that reads the value, or when you
  create it for a value within `max_run_length` and the first 1,024 run lengths. PyTorch does not check
  the hazard, and raises only when no run length keeps a finite probability.
- Rust raises `ValueError` for a hazard function that returns neither one value
  nor one value per run length.
- A streaming detector on Rust reads the prior when you create it, and the hazard
  as described above. You cannot pickle or deep-copy it. While one thread updates
  it, any use from another thread raises `RuntimeError`.

Both backends raise `ValueError` when no run length keeps a positive probability.
There are two causes. One is an observation whose squared distance to the mean,
divided by `beta`, overflows float32 for every run length. With `beta=0.1` that
distance is about 1e19, and a smaller `beta` lowers it. The other is `lam=inf`
once the stream is longer than `max_run_length`.

### Let the library choose the backend

`backend="auto"` runs a call on Rust if the extension is installed and supports
the call, and on PyTorch otherwise. Every function and class that takes
`backend` accepts it, the offline functions included.

```python
def student_t():
    return bcpd.online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)


R_auto, _ = bcpd.online_changepoint_detection(data, hazard, student_t(), backend="auto")
print(bcpd.resolve_backend(data, student_t()))  # rust, or torch without the extension

detector = bcpd.OnlineChangepointDetector(hazard, student_t(), backend="auto")
print(detector.backend)  # the same answer
```

`"auto"` runs PyTorch in these cases:

- The extension is not installed.
- The likelihood is a subclass of a library class, or your own class.
- The device is not the CPU.
- An offline call has a finite `truncate`, data of shape `[T, 0]`, or data or a
  likelihood parameter that require a gradient.
- An offline likelihood has a parameter of a shape that only PyTorch takes: an
  `mu0` with one value per dimension for `StudentT` or `NormalKnownVariance`, or
  a `mu0` or `Psi0` that `MultivariateT` would broadcast, or a `Psi0` that is
  not symmetric.

The library chooses from the arguments, before it computes anything.
`bcpd.resolve_backend(data, likelihood)` returns the choice for a call to one of
the four functions, and takes `truncate` and `device` if the call has them. A
detector has the choice in `detector.backend`.

`"auto"` does not run PyTorch after Rust has rejected an input. A hazard outside
`[0, 1]` or an invalid likelihood parameter raises `ValueError`, as with
`backend="rust"`. Two errors do not depend on the arguments alone, so `"auto"`
can raise them where PyTorch runs:

- A streaming detector on Rust calls the hazard function on the run lengths
  `0 .. 1023` when you create it. A function that fails there raises.
- With `MultivariateT` and `max_run_length`, a detector on Rust raises
  `MemoryError` if its state does not fit.

The return values have the same types, dtypes, and shapes on both backends. The
numbers and some behavior differ, as the lists on this page say. So these can
change when the extension is installed or removed:

- The numbers, by rounding.
- The errors for invalid input, which Rust checks more strictly.
- Whether the call updates the likelihood. PyTorch does, and Rust only reads it.
- Whether you can pickle a streaming detector. On Rust you cannot.

Pass `backend="torch"` or `backend="rust"` when you need one of them.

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
directly. It is the same posterior, in
[less time](performance.md#offline-probability-at-each-position-only) and about a
tenth of the [memory](devices.md#memory).

```python
likelihood = bcpd.offline_likelihoods.StudentT()
log_marginals = bcpd.offline_changepoint_marginals(data, prior, likelihood)

print(torch.where(log_marginals.exp() > 0.5)[0])  # tensor([49, 99])
print(torch.allclose(log_marginals.exp(), probs, atol=1e-9))  # True
```

### On the Rust backend

Both offline functions take `backend="rust"` (experimental).
[Rust backend](#rust-backend-experimental) says which install has it. They take
[`backend="auto"`](#let-the-library-choose-the-backend) too.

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
extension supports every class of `bcpd.offline_likelihoods`, on data of shape
`[T]` or `[T, D]`, with any prior function, which the library calls once per
segment length. A subclass of a likelihood or a device other than the CPU raises
`ValueError`.

On a 2-core Intel laptop with one thread, the Rust backend took
[1/2 to 1/14 of the time of PyTorch](performance.md#rust-backend-against-pytorch),
depending on the function, the likelihood, and the series length.

The backends differ in these ways:

- Log values differ by rounding. The largest difference is 2.6e-11 on a
  benchmark series of 2,000 points, where the log evidence is -2,883. The same
  entries of the table are finite on both backends, including those below
  `exp(-745)`, the smallest float64.
- On a series with level shifts of 300 standard deviations, the log values differ
  by 6.8e-8. For `StudentT` and `NormalKnownVariance`, Rust takes the scatter of
  a segment as a difference of prefix sums of the data minus the mean of the
  series, which loses digits in a segment far from that mean. PyTorch takes the
  scatter relative to the first observation of the segment. Against exact sums,
  the `StudentT` segment log likelihoods of Rust are off by up to 1.6e-8 there,
  and those of PyTorch by up to 2.3e-12.
- On three series with a regime at 1e8 next to one at 0, the segment log
  likelihoods of Rust are off by up to 0.65 nats with `StudentT` and 12 nats
  with `NormalKnownVariance`. Those of PyTorch are within 1.1e-13 nats and
  within 4.2e-16 of their value.
- For `StudentT`, Rust rejects a prior with `alpha0`, `beta0`, or `kappa0` that
  is not positive and finite, or with a `mu0` that is not finite. It also rejects a
  prior function that returns NaN, and a series whose squared distances to its
  mean overflow float64. PyTorch does not check these inputs. Depending on the
  input it raises `ValueError: math domain error` or returns NaN, `inf`, or
  `-inf`, which reads as a probability of 0.
- With `MultivariateT`, the first two differences are 1.4e-11, on 1,000 points
  of 5 dimensions, and 1.3e-9. Neither backend takes prefix sums for this model.
- With `MultivariateT`, a segment that holds a regime at 1e8 and one at 0 has a
  scale matrix of condition number near 1e16. On three such series, the log
  likelihoods of those segments are off by at most 8.5e-8 nats on Rust, which is
  1.8e-10 of their value, and by at most 1.1e-6 nats on PyTorch, which is 1.3e-9.
  Inside one regime, both are within 2.0e-13 nats.
- For `MultivariateT`, both backends reject a `Psi0` that is not positive
  definite. Rust also rejects a `dof0` at or below `dims - 1` and a `Psi0` that
  is not symmetric. It takes a `mu0` of one
  value or of `dims` values and a `Psi0` of shape `[dims, dims]`, where PyTorch
  broadcasts other shapes.
- With `NormalKnownVariance` the first two differences are 2.0e-11, on 2,000
  points, and 4.5e-8. With `Poisson` the first is 2.9e-11, on 2,000 counts.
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
- `StudentT`, `NormalKnownVariance`, and `Poisson` sum the log marginals of the
  dimensions of `[T, D]` data on both backends, with one prior for every
  dimension. Rust rejects an `mu0` that is a tensor of `D` values, which PyTorch
  broadcasts. For `Poisson`, the limit of 2^53 holds for the counts of
  each dimension.
- With `IndependentFeaturesLikelihood` and `FullCovarianceLikelihood`, the first
  two differences are 6.8e-11, on 1,000 points of 5 dimensions, and 4.2e-11.
- For these two models, Rust rejects a series whose squares overflow float64.
  PyTorch returns `-inf` for every segment.
- Rust rejects data of shape `[T, 0]`. In PyTorch, the three models that sum over
  dimensions give such data a log likelihood of 0.
- Rust raises `MemoryError` when its transition matrix of `4 n^2` bytes does not
  fit, where PyTorch raises `RuntimeError` for a table that does not fit.
- Rust raises `ValueError` for a finite `truncate` and for data or a likelihood
  parameter that require a gradient. It does not move an MPS request to the CPU.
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

Pass a `[T, d]` tensor and a multivariate likelihood.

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
