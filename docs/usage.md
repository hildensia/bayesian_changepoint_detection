# Usage

Run the examples on this page in order. Later ones reuse names from earlier
ones.

## Online detection

After each observation, the online detector updates the probability of every
*run length*. The run length is the number of observations since the last
change.

```python
from functools import partial

import torch

from bayesian_changepoint_detection import (
    changepoint_probabilities,
    constant_hazard,
    get_map_changepoints,
    online_changepoint_detection,
    online_likelihoods,
)

# 150 points. The mean moves to 3 at index 50 and back to 0 at index 100.
torch.manual_seed(42)
data = torch.cat([torch.randn(50), torch.randn(50) + 3, torch.randn(50)])

hazard = partial(constant_hazard, 250)  # expect a change about every 250 points
likelihood = online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)

R, map_run_lengths = online_changepoint_detection(data, hazard, likelihood)
```

`R[r, t]` is the probability that the run length is `r` after `t` observations.
`map_run_lengths` holds the most probable run length after each point.

Create a new likelihood object for every run. It accumulates state, so you
cannot use it twice.

### Read changepoints from `R`

You have three ways to get changepoints:

```python
from bayesian_changepoint_detection import viterbi_changepoints

# 1. Follow the most probable run length, and merge starts closer than 10 points.
print(get_map_changepoints(R, min_separation=10))  # tensor([ 50, 100])

# 2. probs[t] is the probability that a segment started at t, computed 10
# observations later. Skip position 0, which always starts a segment.
probs = changepoint_probabilities(R, lag=10)
print(torch.where(probs[1:] > 0.5)[0] + 1)  # tensor([ 50, 100])

# 3. Find the single most probable segmentation of the whole series.
likelihood = online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)
_, starts = viterbi_changepoints(data, hazard, likelihood)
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
from bayesian_changepoint_detection import OnlineChangepointDetector

likelihood = online_likelihoods.StudentT(alpha=0.1, beta=0.01, kappa=1, mu=0)
detector = OnlineChangepointDetector(hazard, likelihood, max_run_length=500)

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

## Offline detection

The offline detector uses the data on both sides of each position.

```python
from bayesian_changepoint_detection import (
    const_prior,
    offline_changepoint_detection,
    offline_likelihoods,
)

prior = partial(const_prior, p=1 / (len(data) + 1))  # flat over segment lengths
Q, P, log_probs = offline_changepoint_detection(data, prior, offline_likelihoods.StudentT())

probs = torch.exp(log_probs).sum(0)  # probs[t] = P(a segment ends at t)
print(torch.where(probs > 0.5)[0])  # tensor([49, 99])
```

`log_probs[j, t]` is the log probability that changepoint number `j` is at `t`.
The sum over `j` gives the probability of any changepoint at `t`. `Q` and `P` are
intermediate tables, which the [API reference](api/detectors.md) describes.

### Only the probability at each position

If `probs` is all you need, `offline_changepoint_marginals` returns its log
directly. It is the same posterior, computed without the tables `P` and
`log_probs`: it needs about a tenth of the memory (and an amount proportional to `T`,
not `T²`, above 8,192 points), and the time no longer
depends on how many changes the data hold (see [Performance](performance.md)).

```python
from bayesian_changepoint_detection import offline_changepoint_marginals

log_marginals = offline_changepoint_marginals(data, prior, offline_likelihoods.StudentT())

print(torch.where(log_marginals.exp() > 0.5)[0])  # tensor([49, 99])
print(torch.allclose(log_marginals.exp(), probs, atol=1e-9))  # True
```

Use `offline_changepoint_detection` when you need `Q`, `P`, or the position of
changepoint number `j`.

## Index conventions

The detectors report the same change one index apart:

- Online functions return the **first point of the new segment**, here 50.
- The offline detector returns the **last point of the old segment**, here 49.

Add 1 to an offline position to get the online one.

## Direction and size of each change

`segment_statistics` takes the segment starts and returns the mean and standard
deviation of each segment, the change in mean, and a Welch z-score.

```python
from bayesian_changepoint_detection import segment_statistics

stats = segment_statistics(data, get_map_changepoints(R, min_separation=10))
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

R, _ = online_changepoint_detection(
    mv_data, hazard, online_likelihoods.MultivariateT(dims=dims)
)
print(get_map_changepoints(R, min_separation=10))  # tensor([ 48, 100])
```

The first start is two points early on this series. `changepoint_probabilities`
shows how the probability spreads over the neighboring positions.

The detectors reject data that is empty, complex, not finite, or of the wrong
shape.
