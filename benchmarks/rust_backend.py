"""
Time ``backend="rust"`` against ``backend="torch"`` through the Python API.

Every timed run is a new process, and the sides alternate: one round holds one
run of each side of a case, in an order that rotates from round to round. So
the sides see the same drift of the machine. A round counts only if the other
processes on the machine kept fewer than ``--other-cpu`` cores busy during
each of its processes. Other rounds are repeated, and stay in the file under
``discarded``.

Needs the extension module, built with optimization (``rust/README.md``), and
``decorator`` for version 0.4. From the repository root::

    python benchmarks/rust_backend.py run --output benchmarks/results/<file>.json
    python benchmarks/rust_backend.py report benchmarks/results/<file>.json
    python benchmarks/rust_backend.py agreement    # largest difference of R
    python benchmarks/rust_backend.py breakdown    # where the time of Rust goes

Workloads (series from ``workloads.make_data``, float64 input, float32 state,
``StudentT(0.1, 0.1, 1, 0)``, 1 thread):

- ``online``: ``online_changepoint_detection``, ``constant_hazard(n / 4)``.
  The third side is version 0.4, the NumPy implementation, in float64.
- ``update``: ``OnlineChangepointDetector(max_run_length=1000)`` with
  ``constant_hazard(250)``, one ``update`` and one read of ``map_run_length``
  per observation. One latency covers both and the loop.
- ``update_many``: the same detector, one call for the whole series.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from performance import _cpu_name, _export, _git  # noqa: E402
from workloads import (  # noqa: E402
    make_data,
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
]
SEGMENT = 250
MAX_RUN_LENGTH = 1000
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


def _detector(backend, max_run_length=MAX_RUN_LENGTH):
    import bayesian_changepoint_detection as bcd

    return bcd.OnlineChangepointDetector(
        partial(bcd.constant_hazard, SEGMENT),
        bcd.StudentT(alpha=0.1, beta=0.1, kappa=1.0, mu=0.0, device="cpu"),
        max_run_length=max_run_length,
        backend=backend,
    )


def _online(backend, data):
    import bayesian_changepoint_detection as bcd

    return bcd.online_changepoint_detection(
        data,
        partial(bcd.constant_hazard, len(data) / 4),
        bcd.StudentT(alpha=0.1, beta=0.1, kappa=1.0, mu=0.0, device="cpu"),
        backend=backend,
    )


def _online_v04(data):
    import bayesian_changepoint_detection.bayesian_models as bm
    import bayesian_changepoint_detection.hazard_functions as hz
    import bayesian_changepoint_detection.online_likelihoods as onl

    return bm.online_changepoint_detection(
        data,
        partial(hz.constant_hazard, len(data) / 4),
        onl.StudentT(alpha=0.1, beta=0.1, kappa=1, mu=0),
    )


def _runner(side, workload, clock):
    """``run(data)``, whose result ``_detections`` reads. ``clock`` receives
    one reading per observation of ``update``."""
    if side == "v0.4":
        return _online_v04
    if workload == "online":
        return partial(_online, side)

    def update(data):
        detector = _detector(side)
        map_run_lengths = np.empty(len(data), dtype=np.int64)
        clock.append(time.perf_counter_ns())
        for t, x in enumerate(data):
            detector.update(x)
            map_run_lengths[t] = detector.map_run_length
            clock.append(time.perf_counter_ns())
        return map_run_lengths

    if workload == "update":
        return update
    return lambda data: _detector(side).update_many(data)


def _detections(workload, output):
    if workload == "online":
        return online_starts(np.asarray(output[0]))
    return starts_from_map_run_lengths(np.asarray(output))


def worker(case):
    side, workload, n_obs = case["side"], case["workload"], case["n"]
    data, truth = make_data(
        n_obs, segment_length=None if workload == "online" else SEGMENT
    )
    warmup, _ = make_data(40, seed=12345)
    if side != "v0.4":
        import torch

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
    module = sys.modules["bayesian_changepoint_detection"]
    result["module_file"] = module.__file__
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
    sys.modules["bayesian_changepoint_rust"] = None
start = time.perf_counter()
import bayesian_changepoint_detection
package = time.perf_counter() - start
loaded = sys.modules.get("bayesian_changepoint_rust") is not None
extension = None
if not {blocked}:
    start = time.perf_counter()
    from bayesian_changepoint_detection._rust_backend import _load_extension
    _load_extension().OnlineDetector(250.0, 0.1, 0.1, 1.0, 0.0).update(0.0)
    extension = time.perf_counter() - start
print(json.dumps([package, extension, loaded]))
"""


def import_times(rounds):
    """Import time of the package without and with the extension, alternating.
    ``without`` blocks the extension's name in ``sys.modules``, which Python
    treats as not installed. ``extension`` is the first use: import of the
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
            assert not loaded, "importing the package imported the extension"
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
    import bayesian_changepoint_rust
    import torch

    if bayesian_changepoint_rust.BUILD_PROFILE != "release":
        sys.exit("the extension was built without optimization (rust/README.md)")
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
        "extension_build": bayesian_changepoint_rust.BUILD_PROFILE,
        "torch_threads": 1,
    }


def run(args):
    report = {
        "environment": _environment(),
        "protocol": {"rounds": args.rounds, "other_cpu": args.other_cpu},
        "results": [],
    }
    with tempfile.TemporaryDirectory() as workdir:
        v04, commit = _export("v0.4", workdir)
        report["environment"]["v0.4"] = commit
        paths = {"v0.4": v04, "torch": os.path.dirname(HERE)}
        paths["rust"] = paths["torch"]
        for workload, n_obs, sides in CASES:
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


def agreement(args):
    """The largest difference of a probability between the backends on the
    benchmark series, over every entry of ``R`` and every update."""
    import torch

    torch.set_num_threads(1)
    for n_obs in (1000, 5000):
        data = torch.as_tensor(make_data(n_obs)[0])
        (R, m), (R_rust, m_rust) = _online("torch", data), _online("rust", data)
        worst = (R - R_rust).abs_().max().item()
        print(f"online {n_obs}: {worst:.2e}, same MAP run lengths {m.equal(m_rust)}")
    data = torch.as_tensor(make_data(50_000, segment_length=SEGMENT)[0])
    on_torch, on_rust = _detector("torch"), _detector("rust")
    worst, same = 0.0, True
    for x in data:
        difference = on_torch.update(x).sub_(on_rust.update(x))
        worst = max(worst, difference.abs_().max().item())
        same &= on_torch.map_run_length == on_rust.map_run_length
    print(f"streaming 50000: {worst:.2e}, same MAP run lengths {same}")


def _timed(f):
    start = time.perf_counter()
    f()
    return time.perf_counter() - start


def breakdown(args):
    """Times the layers of the Rust backend on one series, alternating."""
    import bayesian_changepoint_rust as native
    import torch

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
                    n / 4, *prior
                ).update_many(x),
                "+ matrix, memory already mapped": lambda x=x, n=n_obs, warm=warm: (
                    native.online_changepoint_detection(x, warm, n / 4, *prior)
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
                    native.OnlineDetector(SEGMENT, *prior, k).update, floats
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
    for name in ("run", "breakdown"):
        command = commands.add_parser(name)
        command.add_argument("--rounds", type=int, default=5)
        command.add_argument("--other-cpu", type=float, default=0.3, metavar="CORES")
        if name == "run":
            command.add_argument("--output", required=True)
    commands.add_parser("report").add_argument("file")
    commands.add_parser("agreement")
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
