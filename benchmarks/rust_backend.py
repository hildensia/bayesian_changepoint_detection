"""
Time ``backend="rust"`` against ``backend="torch"`` through the Python API.

Every timed run is a new process, and the sides alternate: one round holds one
run of each side of a case, in an order that rotates from round to round. So
the sides see the same drift of the machine. A round counts only if the other
processes on the machine kept fewer than ``--other-cpu`` cores busy during
each of its processes. Other rounds are repeated, and stay in the file under
``discarded``.

Needs the extension module, built with optimization (``libbcpd/README.md``), and
``decorator`` for version 0.4. From the repository root::

    python benchmarks/rust_backend.py run --output benchmarks/results/<file>.json
    python benchmarks/rust_backend.py report benchmarks/results/<file>.json
    python benchmarks/rust_backend.py agreement    # largest difference of R
    python benchmarks/rust_backend.py breakdown    # where the time of Rust goes

``run --workloads offline,marginals`` times a subset of the workloads, and
the three commands that compute take the same option.

Online workloads (series from ``workloads.make_data``, float64 input, float32
state, ``bcpd.online_likelihoods.StudentT(0.1, 0.1, 1, 0)``, 1 thread):

- ``online``: ``online_changepoint_detection``,
  ``partial(bcpd.constant_hazard, n / 4)``.
  The third side is version 0.4, the NumPy implementation, in float64.
  Its process imports Torch too, as this file does, so its peak RSS is not the
  memory that version 0.4 needs.
- ``update``: ``bcpd.OnlineChangepointDetector`` with ``max_run_length=1000`` and
  ``partial(bcpd.constant_hazard, 250)``, one ``update`` and one read of
  ``map_run_length`` per observation. One latency covers both and the loop.
- ``update_many``: the same detector, one call for the whole series.
- ``online_mv``, ``update_mv`` and ``update_many_mv``: the same three with
  ``make_data(n, dims=5)`` and ``bcpd.online_likelihoods.MultivariateT(dims=5)``.
- ``online_normal``, ``update_normal`` and ``update_many_normal``: the same
  three with ``bcpd.online_likelihoods.NormalKnownVariance()``.
- ``online_poisson``, ``update_poisson`` and ``update_many_poisson``: the
  same three with ``workloads.make_counts`` and
  ``bcpd.online_likelihoods.Poisson()``.
- ``online_nb``, ``update_nb`` and ``update_many_nb``: the first three with
  ``partial(bcpd.negative_binomial_hazard, 3, 3 / mean)`` for the same mean
  segment length, which the Rust backend takes as a table of its values.
- ``viterbi``: ``viterbi_changepoints`` with the series, the likelihood and
  the hazard of ``online``. The scores of Torch are float32, and those of
  Rust are float64.

Offline workloads (the same series, float64 throughout, the default
``bcpd.offline_likelihoods.StudentT`` and
``partial(bcpd.const_prior, p=1 / (n + 1))``, 1 thread):

- ``offline``: ``offline_changepoint_detection``, the tables ``Q``, ``P`` and
  ``Pcp``.
- ``marginals``: ``offline_changepoint_marginals``.
- ``offline_mv`` and ``marginals_mv``: the same two with
  ``make_data(n, dims=5)`` and ``bcpd.offline_likelihoods.MultivariateT(dims=5)``.
- ``offline_normal`` and ``marginals_normal``: the same two with the default
  ``bcpd.offline_likelihoods.NormalKnownVariance``.
- ``offline_poisson`` and ``marginals_poisson``: the same two with
  ``workloads.make_counts`` and ``bcpd.offline_likelihoods.Poisson()``.
- ``offline_independent`` and ``marginals_independent``: the same two with
  ``make_data(n, dims=5)`` and
  ``bcpd.offline_likelihoods.IndependentFeaturesLikelihood``.
- ``offline_full`` and ``marginals_full``: the same two with
  ``make_data(n, dims=5)`` and ``bcpd.offline_likelihoods.FullCovarianceLikelihood``.
- ``offline_columns``, ``offline_normal_columns`` and
  ``offline_poisson_columns``, and the three ``marginals_`` ones: ``StudentT``,
  ``NormalKnownVariance`` and ``Poisson`` on 5 dimensions, with
  ``make_data(n, dims=5)`` or ``make_counts(n, dims=5)``.
"""

import argparse
import datetime
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from functools import partial
from statistics import median

import numpy as np
import torch

import bayesian_changepoint_detection as bcpd
from bayesian_changepoint_detection import (
    bayesian_models,
    hazard_functions,
    offline_likelihoods,
    online_likelihoods,
    priors,
)

# The worker of version 0.4 runs this file too, and that version has no extension.
native = getattr(bcpd, "_native", None)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from performance import _cpu_name, _export, _git  # noqa: E402
from workloads import (  # noqa: E402
    make_counts,
    make_data,
    offline_starts,
    online_starts,
    score,
    starts_from_map_run_lengths,
)

CASES = [
    ("online", 1000, ("torch", "rust", "v0.4")),
    ("online", 5000, ("torch", "rust", "v0.4")),
    ("update", 10_000, ("torch", "rust")),
    ("update", 50_000, ("torch", "rust")),
    ("update_many", 10_000, ("torch", "rust")),
    ("update_many", 50_000, ("torch", "rust")),
    ("online_mv", 1000, ("torch", "rust")),
    ("online_mv", 5000, ("torch", "rust")),
    ("update_mv", 10_000, ("torch", "rust")),
    ("update_many_mv", 10_000, ("torch", "rust")),
    ("online_normal", 1000, ("torch", "rust")),
    ("online_normal", 5000, ("torch", "rust")),
    ("update_normal", 10_000, ("torch", "rust")),
    ("update_many_normal", 10_000, ("torch", "rust")),
    ("online_poisson", 1000, ("torch", "rust")),
    ("online_poisson", 5000, ("torch", "rust")),
    ("update_poisson", 10_000, ("torch", "rust")),
    ("update_many_poisson", 10_000, ("torch", "rust")),
    ("online_nb", 1000, ("torch", "rust")),
    ("online_nb", 5000, ("torch", "rust")),
    ("update_nb", 10_000, ("torch", "rust")),
    ("update_many_nb", 10_000, ("torch", "rust")),
    ("viterbi", 1000, ("torch", "rust")),
    ("viterbi", 5000, ("torch", "rust")),
    ("offline", 500, ("torch", "rust")),
    ("offline", 1000, ("torch", "rust")),
    ("offline", 2000, ("torch", "rust")),
    ("marginals", 1000, ("torch", "rust")),
    ("marginals", 2000, ("torch", "rust")),
    ("marginals", 4000, ("torch", "rust")),
    ("offline_mv", 500, ("torch", "rust")),
    ("offline_mv", 1000, ("torch", "rust")),
    ("marginals_mv", 500, ("torch", "rust")),
    ("marginals_mv", 1000, ("torch", "rust")),
    ("offline_normal", 500, ("torch", "rust")),
    ("offline_normal", 1000, ("torch", "rust")),
    ("offline_normal", 2000, ("torch", "rust")),
    ("marginals_normal", 1000, ("torch", "rust")),
    ("marginals_normal", 2000, ("torch", "rust")),
    ("marginals_normal", 4000, ("torch", "rust")),
    ("offline_poisson", 500, ("torch", "rust")),
    ("offline_poisson", 1000, ("torch", "rust")),
    ("offline_poisson", 2000, ("torch", "rust")),
    ("marginals_poisson", 1000, ("torch", "rust")),
    ("marginals_poisson", 2000, ("torch", "rust")),
    ("marginals_poisson", 4000, ("torch", "rust")),
    ("offline_independent", 500, ("torch", "rust")),
    ("offline_independent", 1000, ("torch", "rust")),
    ("marginals_independent", 500, ("torch", "rust")),
    ("marginals_independent", 1000, ("torch", "rust")),
    ("offline_full", 500, ("torch", "rust")),
    ("offline_full", 1000, ("torch", "rust")),
    ("marginals_full", 500, ("torch", "rust")),
    ("marginals_full", 1000, ("torch", "rust")),
    ("offline_columns", 500, ("torch", "rust")),
    ("offline_columns", 1000, ("torch", "rust")),
    ("offline_columns", 2000, ("torch", "rust")),
    ("marginals_columns", 1000, ("torch", "rust")),
    ("marginals_columns", 2000, ("torch", "rust")),
    ("marginals_columns", 4000, ("torch", "rust")),
    ("offline_normal_columns", 500, ("torch", "rust")),
    ("offline_normal_columns", 1000, ("torch", "rust")),
    ("offline_normal_columns", 2000, ("torch", "rust")),
    ("marginals_normal_columns", 1000, ("torch", "rust")),
    ("marginals_normal_columns", 2000, ("torch", "rust")),
    ("marginals_normal_columns", 4000, ("torch", "rust")),
    ("offline_poisson_columns", 500, ("torch", "rust")),
    ("offline_poisson_columns", 1000, ("torch", "rust")),
    ("offline_poisson_columns", 2000, ("torch", "rust")),
    ("marginals_poisson_columns", 1000, ("torch", "rust")),
    ("marginals_poisson_columns", 2000, ("torch", "rust")),
    ("marginals_poisson_columns", 4000, ("torch", "rust")),
]
WORKLOADS = tuple(dict.fromkeys(workload for workload, _, _ in CASES))
SEGMENT = 250
MAX_RUN_LENGTH = 1000
OFFLINE = ("offline", "marginals")
# Of the workloads whose name ends in `_mv`, `_independent`, `_full` or
# `_columns`.
DIMS = 5
ONE_THREAD = dict.fromkeys(
    ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1"
)


def _other_cpu_seconds():
    """CPU seconds used so far by all other processes (Linux only), except the
    children that this process has waited for. Counted in ticks of 10 ms."""
    with open("/proc/stat") as f:
        user, nice, system, _, _, irq, softirq, steal = map(
            int, f.readline().split()[1:9]
        )
    busy = user + nice + system + irq + softirq + steal
    own = sum(os.times()[:4])
    return busy / os.sysconf("SC_CLK_TCK") - own


def _peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux: KiB


# --- one timed run, in its own process ---------------------------------------


def _student_t():
    return online_likelihoods.StudentT(
        alpha=0.1, beta=0.1, kappa=1.0, mu=0.0, device="cpu"
    )


def _multivariate_t(dims=DIMS):
    return online_likelihoods.MultivariateT(dims=dims, device="cpu")


def _normal_known_variance():
    return online_likelihoods.NormalKnownVariance(device="cpu")


def _poisson():
    return online_likelihoods.Poisson(device="cpu")


# Suffix of a workload -> its online likelihood and its series, a function
# of ``n_obs``, ``seed`` and ``segment_length``. No suffix is ``StudentT``.
# The offline workloads of the last five have no online counterpart.
# ``_split`` takes the first suffix that fits, so ``_columns`` is last.
MODELS = {
    "": (_student_t, make_data),
    "_mv": (_multivariate_t, partial(make_data, dims=DIMS)),
    "_normal": (_normal_known_variance, make_data),
    "_poisson": (_poisson, make_counts),
    "_nb": (_student_t, make_data),
    "_independent": (None, partial(make_data, dims=DIMS)),
    "_full": (None, partial(make_data, dims=DIMS)),
    "_normal_columns": (None, partial(make_data, dims=DIMS)),
    "_poisson_columns": (None, partial(make_counts, dims=DIMS)),
    "_columns": (None, partial(make_data, dims=DIMS)),
}


def _constant(mean):
    return partial(hazard_functions.constant_hazard, mean)


def _negative_binomial(mean):
    return partial(hazard_functions.negative_binomial_hazard, 3, 3 / mean)


# Suffix of a workload -> its hazard, a function of the mean segment length.
# Every other workload has the constant hazard.
HAZARDS = {"_nb": _negative_binomial}


# Suffix of an offline workload -> its likelihood class. Version 0.4 lacks most.
OFFLINE_MODELS = {
    suffix: getattr(offline_likelihoods, name, None)
    for suffix, name in {
        "": "StudentT",
        "_mv": "MultivariateT",
        "_normal": "NormalKnownVariance",
        "_poisson": "Poisson",
        "_independent": "IndependentFeaturesLikelihood",
        "_full": "FullCovarianceLikelihood",
        "_normal_columns": "NormalKnownVariance",
        "_poisson_columns": "Poisson",
        "_columns": "StudentT",
    }.items()
}


def _split(workload):
    """``online_mv`` as ``("online", "_mv")``."""
    for suffix in MODELS:
        if suffix and workload.endswith(suffix):
            return workload.removesuffix(suffix), suffix
    return workload, ""


def _detector(
    backend, max_run_length=MAX_RUN_LENGTH, likelihood=_student_t, hazard=_constant
):
    return bcpd.OnlineChangepointDetector(
        hazard(SEGMENT),
        likelihood(),
        max_run_length=max_run_length,
        backend=backend,
    )


def _online(backend, data, likelihood=_student_t, hazard=_constant):
    return bayesian_models.online_changepoint_detection(
        data,
        hazard(len(data) / 4),
        likelihood(),
        backend=backend,
    )


def _viterbi(backend, data, likelihood=_student_t, hazard=_constant):
    return bayesian_models.viterbi_changepoints(
        data,
        hazard(len(data) / 4),
        likelihood(),
        backend=backend,
    )


def _online_v04(data):
    return bayesian_models.online_changepoint_detection(
        data,
        partial(hazard_functions.constant_hazard, len(data) / 4),
        online_likelihoods.StudentT(alpha=0.1, beta=0.1, kappa=1, mu=0),
    )


def _offline(backend, data, likelihood=offline_likelihoods.StudentT):
    return bayesian_models.offline_changepoint_detection(
        data,
        partial(priors.const_prior, p=1.0 / (len(data) + 1)),
        likelihood(device="cpu"),
        backend=backend,
    )


def _marginals(backend, data, likelihood=offline_likelihoods.StudentT):
    return bayesian_models.offline_changepoint_marginals(
        data,
        partial(priors.const_prior, p=1.0 / (len(data) + 1)),
        likelihood(device="cpu"),
        backend=backend,
    )


def _runner(side, workload, clock):
    """``run(data)``, whose result ``_detections`` reads. ``clock`` receives
    one reading per observation of ``update``."""
    if side == "v0.4":
        return _online_v04
    workload, suffix = _split(workload)
    likelihood, _ = MODELS[suffix]
    model = {"likelihood": likelihood, "hazard": HAZARDS.get(suffix, _constant)}
    if workload == "online":
        return partial(_online, side, **model)
    if workload == "viterbi":
        return partial(_viterbi, side, **model)
    if workload in OFFLINE:
        run = _offline if workload == "offline" else _marginals
        return partial(run, side, likelihood=OFFLINE_MODELS[suffix])

    def update(data):
        detector = _detector(side, **model)
        map_run_lengths = np.empty(len(data), dtype=np.int64)
        clock.append(time.perf_counter_ns())
        for t, x in enumerate(data):
            detector.update(x)
            map_run_lengths[t] = detector.map_run_length
            clock.append(time.perf_counter_ns())
        return map_run_lengths

    if workload == "update":
        return update
    return lambda data: _detector(side, **model).update_many(data)


def _detections(workload, output):
    workload, _ = _split(workload)
    if workload == "online":
        return online_starts(np.asarray(output[0]))
    if workload == "viterbi":
        return output[1].tolist()
    if workload == "offline":
        return offline_starts(output[2].exp().sum(0).numpy())
    if workload == "marginals":
        return offline_starts(output.exp().numpy())
    return starts_from_map_run_lengths(np.asarray(output))


def worker(case):
    side, workload, n_obs = case["side"], case["workload"], case["n"]
    base, suffix = _split(workload)
    _, series = MODELS[suffix]
    streaming = base in ("update", "update_many")
    data, truth = series(n_obs, segment_length=SEGMENT if streaming else None)
    warmup, _ = series(40, seed=12345)
    if side != "v0.4":
        torch.set_num_threads(1)
        data, warmup = torch.as_tensor(data), torch.as_tensor(warmup)
    clock = []
    run = _runner(side, workload, clock)
    run(warmup)
    clock.clear()

    rss, other = _peak_rss(), _other_cpu_seconds()
    start = time.perf_counter()
    output = run(data)
    seconds = time.perf_counter() - start
    result = {
        "seconds": seconds,
        "other_cpu": max(_other_cpu_seconds() - other, 0.0) / seconds,
        "peak_rss_bytes": _peak_rss(),
        "peak_rss_increase_bytes": _peak_rss() - rss,
    }
    if clock:
        latency = np.diff(clock) / 1e3
        result["latency_us"] = {
            **{f"p{q}": float(np.percentile(latency, q)) for q in (50, 95, 99)},
            "max": float(latency.max()),
        }
    detected = _detections(workload, output)  # after the memory was read
    result.update(detected=detected, f1=score(detected, truth)["f1"])
    result["module_file"] = bcpd.__file__
    return result


def _in_new_process(argument, pythonpath):
    """The result of ``worker``. ``process_other_cpu`` covers the life of the
    process, some seconds, because a run of 20 ms is two ticks long."""
    other, start = _other_cpu_seconds(), time.perf_counter()
    completed = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "worker", json.dumps(argument)],
        capture_output=True,
        text=True,
        env={**os.environ, **ONE_THREAD, "PYTHONPATH": pythonpath},
    )
    if completed.returncode != 0:
        sys.exit(f"{argument} failed:\n{completed.stderr}")
    other = _other_cpu_seconds() - other
    result = json.loads(completed.stdout.splitlines()[-1])
    result["process_other_cpu"] = max(other, 0.0) / (time.perf_counter() - start)
    return result


def _quiet(result, cores):
    """Whether other processes used fewer than ``cores`` around the run and,
    if it is long enough to tell, during it."""
    during = result["other_cpu"] if result["seconds"] >= 1 else 0.0
    return max(result["process_other_cpu"], during) < cores


# --- import time -------------------------------------------------------------

_IMPORT = """
import json, sys, time
if {blocked}:
    sys.modules["bayesian_changepoint_detection._native"] = None
start = time.perf_counter()
import bayesian_changepoint_detection
package = time.perf_counter() - start
loaded = sys.modules.get("bayesian_changepoint_detection._native") is not None
extension = None
if not {blocked}:
    start = time.perf_counter()
    from bayesian_changepoint_detection._rust_backend import _load_extension
    prior = ("student_t", 0.1, 0.1, 1.0, 0.0)
    _load_extension().OnlineDetector(250.0, prior).update(0.0)
    extension = time.perf_counter() - start
print(json.dumps([package, extension, loaded]))
"""


def import_times(rounds):
    """Import time of the package without and with the extension, alternating.
    ``without`` blocks the extension's name in ``sys.modules``, which Python
    treats as not installed. ``extension`` is the first use: lookup of the
    module, a detector and one update."""
    times = {"without": [], "with": [], "extension": []}
    for i in range(rounds):
        for blocked in (True, False) if i % 2 else (False, True):
            output = subprocess.run(
                [sys.executable, "-c", _IMPORT.format(blocked=blocked)],
                capture_output=True,
                text=True,
                check=True,
                env={**os.environ, **ONE_THREAD, "PYTHONPATH": os.path.dirname(HERE)},
            ).stdout
            package, extension, loaded = json.loads(output)
            assert loaded != blocked, "the extension was not blocked"
            times["without" if blocked else "with"].append(package)
            if not blocked:
                times["extension"].append(extension)
    return times


# --- driver ------------------------------------------------------------------


def _wait_until_quiet(cores, seconds=5):
    while True:
        before = _other_cpu_seconds()
        time.sleep(seconds)
        if (_other_cpu_seconds() - before) / seconds < cores:
            return


def _environment():
    if native is None:
        sys.exit("the extension is not installed (libbcpd/README.md)")
    if native.BUILD_PROFILE != "release":
        sys.exit("the extension was built without optimization (libbcpd/README.md)")
    return {
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "commit": _git("describe", "--always", "--dirty", "--tags"),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "rustc": subprocess.run(
            ["rustc", "--version"], capture_output=True, text=True
        ).stdout.strip(),
        "extension_build": native.BUILD_PROFILE,
        "torch_threads": 1,
    }


def run(args):
    report = {
        "environment": _environment(),
        "protocol": {"rounds": args.rounds, "other_cpu": args.other_cpu},
        "results": [],
    }
    cases = [case for case in CASES if case[0] in args.workloads]
    with tempfile.TemporaryDirectory() as workdir:
        paths = {"torch": os.path.dirname(HERE)}
        paths["rust"] = paths["torch"]
        if any("v0.4" in sides for _, _, sides in cases):
            paths["v0.4"], report["environment"]["v0.4"] = _export("v0.4", workdir)
        for workload, n_obs, sides in cases:
            kept, discarded = [], []
            while len(kept) < args.rounds:
                shift = len(kept) % len(sides)
                rounds = {}
                for side in sides[shift:] + sides[:shift]:
                    _wait_until_quiet(args.other_cpu)
                    case = {"side": side, "workload": workload, "n": n_obs}
                    rounds[side] = _in_new_process(case, paths[side])
                    source = os.path.realpath(rounds[side].pop("module_file"))
                    assert source.startswith(os.path.realpath(paths[side])), source
                quiet = all(_quiet(r, args.other_cpu) for r in rounds.values())
                (kept if quiet else discarded).append(rounds)
                print(
                    workload,
                    n_obs,
                    {side: round(r["seconds"], 4) for side, r in rounds.items()},
                    "" if quiet else "discarded",
                    flush=True,
                )
            detections = {
                json.dumps(r["detected"]) for one in kept for r in one.values()
            }
            report["results"].append(
                {
                    "workload": workload,
                    "n": n_obs,
                    "same_detections": len(detections) == 1,
                    "rounds": kept,
                    "discarded": discarded,
                }
            )
            _save(report, args.output)
    if "online" in args.workloads:
        _wait_until_quiet(args.other_cpu)
        report["import_seconds"] = import_times(args.rounds)
        _save(report, args.output)
    return report


def _save(report, path):
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")


# --- report ------------------------------------------------------------------


def _spread(values, scale=1.0, digits=3):
    low, mid, high = (scale * f(values) for f in (min, median, max))
    return f"{mid:.{digits}g} ({low:.{digits}g} to {high:.{digits}g})"


def print_report(report):
    print(json.dumps(report["environment"], indent=2))
    print("\nMedian (fastest to slowest). Speedup: median of the ratio per round.\n")
    print(
        "| Workload | n | Runs | Torch, ms | Rust, ms | Torch / Rust | 0.4, ms | Same detections | F1 |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for case in report["results"]:
        rounds = case["rounds"]

        def column(side, key="seconds", rounds=rounds):
            return [r[side][key] for r in rounds if side in r]

        ratios = [r["torch"]["seconds"] / r["rust"]["seconds"] for r in rounds]
        v04 = column("v0.4")
        print(
            f"| {case['workload']} | {case['n']} | {len(rounds)} "
            f"| {_spread(column('torch'), 1e3)} | {_spread(column('rust'), 1e3)} "
            f"| {_spread(ratios)} | {_spread(v04, 1e3) if v04 else ''} "
            f"| {case['same_detections']} | {median(column('rust', 'f1')):.2f} |"
        )
    print("\n| Workload | n | Side | p50, us | p95, us | p99, us | max, us |")
    print("|---|---|---|---|---|---|---|")
    for case in report["results"]:
        for side in ("torch", "rust"):
            latencies = [r[side].get("latency_us") for r in case["rounds"]]
            if latencies[0]:
                cells = [
                    _spread([one[q] for one in latencies])
                    for q in ("p50", "p95", "p99", "max")
                ]
                print(
                    f"| {case['workload']} | {case['n']} | {side} | "
                    + " | ".join(cells)
                    + " |"
                )
    print("\n| Workload | n | Side | Peak RSS, MiB | Increase in the call, MiB |")
    print("|---|---|---|---|---|")
    for case in report["results"]:
        for side in case["rounds"][0]:
            peak, increase = (
                [r[side][key] for r in case["rounds"]]
                for key in ("peak_rss_bytes", "peak_rss_increase_bytes")
            )
            print(
                f"| {case['workload']} | {case['n']} | {side} "
                f"| {_spread(peak, 2**-20)} | {_spread(increase, 2**-20)} |"
            )
    print("\n| Import | Seconds |")
    print("|---|---|")
    for key, values in report.get("import_seconds", {}).items():  # last to be saved
        print(f"| {key} | {_spread(values)} |")
    discarded = sum(len(case["discarded"]) for case in report["results"])
    print(f"\nRounds discarded because of other processes: {discarded}")


# --- agreement and breakdown, in this process --------------------------------


def _log_difference(expected, actual):
    """The largest difference of two log tables. They must have the same
    finite entries."""
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(actual), finite)
    return (actual[finite] - expected[finite]).abs().max().item()


def offline_agreement(suffix, lengths):
    """The largest difference of a log value between the backends on the
    benchmark series, over every entry of each table."""
    likelihood, series = OFFLINE_MODELS[suffix], MODELS[suffix][1]
    for n_obs in lengths:
        data = torch.as_tensor(series(n_obs)[0])
        expected, actual = (
            _marginals(side, data, likelihood) for side in ("torch", "rust")
        )
        same = offline_starts(expected.exp().numpy()) == offline_starts(
            actual.exp().numpy()
        )
        line = f"marginals {_log_difference(expected, actual):.1e}"
        if n_obs <= 2000:
            tables, rust = (
                _offline(side, data, likelihood) for side in ("torch", "rust")
            )
            Q, P, Pcp = (_log_difference(e, a) for e, a in zip(tables, rust))
            finite = rust[2][torch.isfinite(rust[2])]
            same &= _detections("offline", tables) == _detections("offline", rust)
            line += (
                f", Q {Q:.1e} (|Q[0]| = {-tables[0][0].item():.0f}), P {P:.1e}, "
                f"Pcp {Pcp:.1e} over {finite.numel()} finite entries, "
                f"{int((finite < -745).sum())} of them below exp(-745)"
            )
        print(f"offline{suffix} {n_obs}: {line}, same detections {same}")


def viterbi_agreement():
    """Whether the backends return the same path on the benchmark series,
    with every online likelihood and with both hazards."""
    for suffix, (likelihood, series) in MODELS.items():
        if likelihood is None:
            continue
        model = {"likelihood": likelihood, "hazard": HAZARDS.get(suffix, _constant)}
        for n_obs in (1000, 5000):
            data = torch.as_tensor(series(n_obs)[0])
            path, changepoints = _viterbi("torch", data, **model)
            same = path.equal(_viterbi("rust", data, **model)[0])
            print(
                f"viterbi{suffix} {n_obs}: same path {same}, "
                f"changepoints {changepoints.tolist()}"
            )


def agreement(args):
    """The largest difference of a probability between the backends on the
    benchmark series, over every entry of ``R`` and every update."""
    torch.set_num_threads(1)
    chosen = {_split(workload) for workload in args.workloads}
    if ("viterbi", "") in chosen:
        viterbi_agreement()
        chosen.remove(("viterbi", ""))
    for suffix in OFFLINE_MODELS:
        if {("offline", suffix), ("marginals", suffix)} & chosen:
            short = suffix in ("_mv", "_independent", "_full")
            lengths = (500, 1000) if short else (500, 1000, 2000, 4000)
            offline_agreement(suffix, lengths)
    online = {suffix for workload, suffix in chosen if workload not in OFFLINE}
    for suffix, (likelihood, series) in MODELS.items():
        if suffix not in online:
            continue
        stream = 10_000 if suffix else 50_000
        model = {"likelihood": likelihood, "hazard": HAZARDS.get(suffix, _constant)}
        for n_obs in (1000, 5000):
            data = torch.as_tensor(series(n_obs)[0])
            R, m = _online("torch", data, **model)
            R_rust, m_rust = _online("rust", data, **model)
            worst = R.sub_(R_rust).abs_().max().item()
            print(
                f"online{suffix} {n_obs}: {worst:.2e}, "
                f"same MAP run lengths {m.equal(m_rust)}"
            )
        data = series(stream, segment_length=SEGMENT)[0]
        on_torch, on_rust = (_detector(side, **model) for side in ("torch", "rust"))
        worst, same = 0.0, True
        for x in torch.as_tensor(data):
            difference = on_torch.update(x).sub_(on_rust.update(x))
            worst = max(worst, difference.abs_().max().item())
            same &= on_torch.map_run_length == on_rust.map_run_length
        print(f"streaming{suffix} {stream}: {worst:.2e}, same MAP run lengths {same}")


def _timed(f):
    start = time.perf_counter()
    f()
    return time.perf_counter() - start


def offline_breakdown(show):
    """The layers of the offline functions on Rust. The kernel is the call
    of the extension with the prior already a table."""
    prior = ("student_t", 1.0, 1.0, 1.0, 0.0)
    for n_obs in (1000, 2000):
        x = make_data(n_obs)[0][:, None]
        data = torch.as_tensor(x)
        prior_function = partial(priors.const_prior, p=1.0 / (n_obs + 1))
        log_prior = np.array([prior_function(k) for k in range(1, n_obs)])
        Q = np.zeros(n_obs)
        P, Pcp = np.zeros((n_obs, n_obs)), np.zeros((n_obs - 1, n_obs - 1))
        print(f"offline {n_obs}")
        show(
            "ms",
            1e3,
            {
                "marginals: kernel": lambda x=x, g=log_prior: (
                    native.offline_changepoint_marginals(x, g, prior)
                ),
                "marginals: the public function": lambda data=data: _marginals(
                    "rust", data
                ),
                "table: kernel, memory already mapped": (
                    lambda x=x, g=log_prior, Q=Q, P=P, Pcp=Pcp: (
                        native.offline_changepoint_detection(x, g, Q, P, Pcp, prior)
                    )
                ),
                "table: the public function": lambda data=data: _offline("rust", data),
                "the prior, one call per length": lambda n=n_obs, f=prior_function: (
                    bcpd.torch.bayesian_models._log_length_prior(
                        f, n, torch.device("cpu")
                    )
                ),
            },
        )


def offline_multivariate_breakdown(show):
    """The marginals with the multivariate model by dimension, and the
    layers of the two functions at ``DIMS`` dimensions. A series of ``n``
    points has ``n (n + 1) / 2`` segments, and the marginals take the
    likelihood of each twice."""
    n_obs = 1000
    segments = n_obs * (n_obs + 1)
    prior_function = partial(priors.const_prior, p=1.0 / (n_obs + 1))
    log_prior = np.array([prior_function(k) for k in range(1, n_obs)])

    def kernel(dims):
        x = make_data(n_obs, dims=dims)[0].reshape(n_obs, dims)
        likelihood = bcpd.torch._rust_adapter.parse_offline_model(
            offline_likelihoods.MultivariateT(device="cpu"), torch.device("cpu")
        )(torch.as_tensor(x))
        return lambda: native.offline_changepoint_marginals(x, log_prior, likelihood)

    student_t = ("student_t", 1.0, 1.0, 1.0, 0.0)
    x = make_data(n_obs)[0][:, None]
    print(f"marginals_mv {n_obs}, kernel per evaluation of a segment")
    show(
        "ns",
        1e9 / segments,
        {
            "StudentT": lambda: native.offline_changepoint_marginals(
                x, log_prior, student_t
            ),
            **{
                f"MultivariateT, {dims} dimensions": kernel(dims)
                for dims in (1, 2, 5, 10, 20)
            },
        },
    )
    data = torch.as_tensor(make_data(n_obs, dims=DIMS)[0])
    print(f"offline_mv and marginals_mv {n_obs}, {DIMS} dimensions")
    show(
        "ms",
        1e3,
        {
            "marginals: kernel": kernel(DIMS),
            "marginals: the public function": lambda: _marginals(
                "rust", data, offline_likelihoods.MultivariateT
            ),
            "table: the public function": lambda: _offline(
                "rust", data, offline_likelihoods.MultivariateT
            ),
        },
    )


def offline_scalar_breakdown(show):
    """The marginals with the three univariate models in the kernel, and the
    layers of the two functions above it. A series of ``n`` points has
    ``n (n + 1) / 2`` segments, and the marginals take the likelihood of each
    twice."""
    n_obs = 1000
    segments = n_obs * (n_obs + 1)
    prior_function = partial(priors.const_prior, p=1.0 / (n_obs + 1))
    log_prior = np.array([prior_function(k) for k in range(1, n_obs)])
    cases = {
        "StudentT": ("", ("student_t", 1.0, 1.0, 1.0, 0.0)),
        "NormalKnownVariance": ("_normal", ("normal_known_variance", 1.0, 0.0, 1.0)),
        "Poisson": ("_poisson", ("poisson", 1.0, 1.0)),
    }
    kernels = {}
    for name, (suffix, likelihood) in cases.items():
        x = MODELS[suffix][1](n_obs)[0][:, None]
        kernels[name] = lambda x=x, likelihood=likelihood: (
            native.offline_changepoint_marginals(x, log_prior, likelihood)
        )
    # All zeros: no segment calls lgamma.
    kernels["Poisson, counts all 0"] = lambda: native.offline_changepoint_marginals(
        np.zeros((n_obs, 1)), log_prior, cases["Poisson"][1]
    )
    print(f"marginals {n_obs}, kernel per evaluation of a segment")
    show("ns", 1e9 / segments, kernels)
    for name, (suffix, _) in list(cases.items())[1:]:
        data = torch.as_tensor(MODELS[suffix][1](n_obs)[0])
        likelihood = OFFLINE_MODELS[suffix]
        print(f"offline{suffix} and marginals{suffix} {n_obs}")
        show(
            "ms",
            1e3,
            {
                "marginals: kernel": kernels[name],
                "marginals: the public function, Rust": lambda d=data, f=likelihood: (
                    _marginals("rust", d, f)
                ),
                "marginals: the public function, Torch": lambda d=data, f=likelihood: (
                    _marginals("torch", d, f)
                ),
                "table: the public function, Rust": lambda d=data, f=likelihood: (
                    _offline("rust", d, f)
                ),
                "table: the public function, Torch": lambda d=data, f=likelihood: (
                    _offline("torch", d, f)
                ),
            },
        )


def multivariate_breakdown(show):
    """The kernel of the multivariate model by dimension, and the layers
    above it. A series of ``n`` points has ``n (n + 1) / 2`` pairs of an
    observation and a run length, which the kernel scores and updates."""
    n_obs = 2000
    pairs = n_obs * (n_obs + 1) / 2
    series = {dims: make_data(n_obs, dims=dims)[0] for dims in (1, 2, 5, 10, 20)}
    series[1] = series[1][:, None]

    def kernel(dims):
        model = bcpd.torch._rust_adapter.parse_model(
            partial(hazard_functions.constant_hazard, n_obs / 4),
            _multivariate_t(dims),
            torch.device("cpu"),
        )
        return native.OnlineDetector(model.hazard, model.likelihood).update_many(
            series[dims]
        )

    student_t = ("student_t", 0.1, 0.1, 1.0, 0.0)
    print(f"online_mv {n_obs}, kernel per observation and run length")
    show(
        "ns",
        1e9 / pairs,
        {
            "StudentT": lambda: native.OnlineDetector(n_obs / 4, student_t).update_many(
                series[1]
            ),
            **{
                f"MultivariateT, {dims} dimensions": partial(kernel, dims)
                for dims in series
            },
        },
    )
    data = torch.as_tensor(series[DIMS])
    print(f"online_mv {n_obs}, {DIMS} dimensions")
    show(
        "ms",
        1e3,
        {
            "kernel (no matrix)": partial(kernel, DIMS),
            "the public function": lambda: _online("rust", data, _multivariate_t),
        },
    )


def scalar_breakdown(show):
    """The kernels of the three univariate models, and the public function
    above them. A series of ``n`` points has ``n (n + 1) / 2`` pairs of an
    observation and a run length."""
    n_obs = 2000
    pairs = n_obs * (n_obs + 1) / 2
    hazard = partial(hazard_functions.constant_hazard, n_obs / 4)
    kernels = {}
    for name, suffix in (
        ("StudentT", ""),
        ("NormalKnownVariance", "_normal"),
        ("Poisson", "_poisson"),
    ):
        likelihood, series = MODELS[suffix]
        model = bcpd.torch._rust_adapter.parse_model(
            hazard, likelihood(), torch.device("cpu")
        )
        x = series(n_obs)[0][:, None]
        kernels[name] = lambda model=model, x=x: native.OnlineDetector(
            model.hazard, model.likelihood
        ).update_many(x)
    # All zeros: the two lgamma terms of the Poisson density are equal.
    kernels["Poisson, counts all 0"] = lambda: native.OnlineDetector(
        n_obs / 4, ("poisson", 1.0, 1.0)
    ).update_many(np.zeros((n_obs, 1)))
    print(f"online {n_obs}, kernel per observation and run length")
    show("ns", 1e9 / pairs, kernels)
    for suffix in ("_normal", "_poisson"):
        likelihood, series = MODELS[suffix]
        data = torch.as_tensor(series(n_obs)[0])
        print(f"online{suffix} {n_obs}")
        show(
            "ms",
            1e3,
            {
                "the public function, Rust": lambda data=data, f=likelihood: _online(
                    "rust", data, f
                ),
                "the public function, Torch": lambda data=data, f=likelihood: _online(
                    "torch", data, f
                ),
            },
        )


def viterbi_breakdown(show):
    """The kernel of ``viterbi_changepoints`` and the public function above
    it, next to the kernel of the online detector, which scores the same
    pairs of an observation and a run length in float32."""
    prior = ("student_t", 0.1, 0.1, 1.0, 0.0)
    for n_obs in (1000, 5000):
        x = make_data(n_obs)[0][:, None]
        data = torch.as_tensor(x[:, 0])
        print(f"viterbi {n_obs}")
        show(
            "ms",
            1e3,
            {
                "kernel": lambda x=x, n=n_obs: native.viterbi_changepoints(
                    x, n / 4, prior
                ),
                "the public function": lambda data=data: _viterbi("rust", data),
                "kernel of the online detector (no matrix)": lambda x=x, n=n_obs: (
                    native.OnlineDetector(n / 4, prior).update_many(x)
                ),
            },
        )


def breakdown(args):
    """Times the layers of the Rust backend on one series, alternating."""
    torch.set_num_threads(1)
    _environment()  # stops on a build without optimization
    prior = (0.1, 0.1, 1.0, 0.0)

    def show(unit, scale, layers):
        times = {name: [] for name in layers}
        _wait_until_quiet(args.other_cpu)
        for f in layers.values():
            f()
        for _ in range(args.rounds):
            for name, f in layers.items():
                times[name].append(_timed(f))
        for name, values in times.items():
            print(f"  {name:<44} {_spread(values, scale)} {unit}")

    if {"offline", "marginals"} & set(args.workloads):
        offline_breakdown(show)
    if {"offline_mv", "marginals_mv"} & set(args.workloads):
        offline_multivariate_breakdown(show)
    scalar = {"offline_normal", "marginals_normal", "offline_poisson"}
    if (scalar | {"marginals_poisson"}) & set(args.workloads):
        offline_scalar_breakdown(show)
    if "online_mv" in args.workloads:
        multivariate_breakdown(show)
    if {"online_normal", "online_poisson"} & set(args.workloads):
        scalar_breakdown(show)
    if "viterbi" in args.workloads:
        viterbi_breakdown(show)
    if not {"online", "update", "update_many"} & set(args.workloads):
        return
    prior = ("student_t", *prior)
    for n_obs in (1000, 5000):
        x = make_data(n_obs)[0]
        data, side = torch.as_tensor(x), n_obs + 1
        warm = np.zeros((side, side), np.float32)
        print(f"online {n_obs}")
        show(
            "ms",
            1e3,
            {
                "kernel (no matrix)": lambda x=x, n=n_obs: native.OnlineDetector(
                    n / 4, prior
                ).update_many(x[:, None]),
                "+ matrix, memory already mapped": lambda x=x, n=n_obs, warm=warm: (
                    native.online_changepoint_detection(x[:, None], warm, n / 4, prior)
                ),
                "+ new memory, Python (the public function)": lambda data=data: _online(
                    "rust", data
                ),
            },
        )
    x = make_data(10_000, segment_length=SEGMENT)[0]
    data, floats = torch.as_tensor(x), x.tolist()

    def loop(update, values):
        for value in values:
            update(value)

    for bound in (1, 250, 1000):
        print(f"streaming, max_run_length={bound}, per observation")
        show(
            "us",
            1e6 / len(x),
            {
                "kernel (update_many)": lambda k=bound: _detector(
                    "rust", k
                ).update_many(data),
                "+ one native call each, array result": lambda k=bound: loop(
                    native.OnlineDetector(SEGMENT, prior, k).update, floats
                ),
                "+ Python, tensor result, float input": lambda k=bound: loop(
                    _detector("rust", k).update, floats
                ),
                "+ tensor input": lambda k=bound: loop(
                    _detector("rust", k).update, data
                ),
            },
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def workloads(text):
        chosen = text.split(",")
        if unknown := set(chosen) - set(WORKLOADS):
            raise argparse.ArgumentTypeError(f"unknown workloads: {sorted(unknown)}")
        return chosen

    for name in ("run", "breakdown", "agreement"):
        command = commands.add_parser(name)
        command.add_argument(
            "--workloads",
            type=workloads,
            default=list(WORKLOADS),
            help=f"comma-separated subset of {', '.join(WORKLOADS)}",
        )
        if name == "agreement":
            continue
        command.add_argument("--rounds", type=int, default=5)
        command.add_argument("--other-cpu", type=float, default=0.3, metavar="CORES")
        if name == "run":
            command.add_argument("--output", required=True)
    commands.add_parser("report").add_argument("file")
    commands.add_parser("worker").add_argument("case", type=json.loads)
    args = parser.parse_args()
    if args.command == "worker":
        print(json.dumps(worker(args.case)))
    elif args.command == "run":
        print_report(run(args))
    elif args.command == "report":
        with open(args.file) as f:
            print_report(json.load(f))
    else:
        {"agreement": agreement, "breakdown": breakdown}[args.command](args)


if __name__ == "__main__":
    main()
