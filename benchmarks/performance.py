"""
Time the detectors, and compare released versions on the same workloads.

Every (version, workload, size) case runs in a fresh process (``_worker.py``)
against an exported copy of that version (``git archive <tag>``), so versions
cannot share imports, caches or thread pools. Each case runs a warm-up on a
small series, then ``--repeats`` timed runs on the benchmark series (fewer
when they exceed ``--budget`` seconds); the report gives the median and the
range. Each run is also scored against the true changepoints (F1 with a
margin of 5 observations), so a fast version that misses changes shows up.

Run from the repository root::

    python benchmarks/performance.py                       # full suite, all versions
    python benchmarks/performance.py --versions current    # this checkout only
    python benchmarks/performance.py --suite quick         # CI runs it, about 30 s with --repeats 1
    python benchmarks/performance.py --report benchmarks/results/<file>.json
    python benchmarks/performance.py --rerun benchmarks/results/<file>.json

Versions: ``current`` (this checkout, uncommitted changes included) and any
git ref (a tag, a branch such as ``origin/master``, a commit), by default
``v1.1.0``, ``v1.0.0`` and ``v0.4`` (the NumPy implementation, which
additionally needs ``scipy`` and ``decorator``). A ref other than those three
is run with the current adapter, so ``--versions current,origin/master``
times a branch against master.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import tempfile
from statistics import median

# Seconds to import the package in a fresh interpreter, and the part of it that
# is ``import torch`` (null for v0.4, which does not use it).
IMPORT_PROBE = """
import json, sys, time
uses_torch = sys.argv[1] != "v0.4"
start = time.perf_counter()
if uses_torch:
    import torch
torch_done = time.perf_counter()
import bayesian_changepoint_detection
end = time.perf_counter()
print(json.dumps({
    "import_seconds": end - start,
    "import_torch_seconds": torch_done - start if uses_torch else None,
}))
"""

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

ALL_VERSIONS = ("current", "v1.1.0", "v1.0.0", "v0.4")

# (workload, dims, sizes, versions that support it)
SUITES = {
    "full": [
        ("offline", 1, (250, 500, 1000, 2000), ALL_VERSIONS),
        ("offline", 5, (250, 500, 1000), ("current", "v1.1.0", "v1.0.0")),
        ("marginals", 1, (250, 500, 1000, 2000), ("current",)),
        ("online", 1, (250, 500, 1000, 2000, 5000), ALL_VERSIONS),
        ("online", 5, (250, 500, 1000), ALL_VERSIONS),
        ("streaming", 1, (10_000, 50_000), ("current",)),
    ],
    "quick": [
        ("offline", 1, (100, 200), ALL_VERSIONS),
        ("offline", 5, (100,), ("current", "v1.1.0", "v1.0.0")),
        ("marginals", 1, (100,), ("current",)),
        ("online", 1, (100, 200), ALL_VERSIONS),
        ("online", 5, (100,), ALL_VERSIONS),
        ("streaming", 1, (1000,), ("current",)),
    ],
}


# What defines a case; the worker's result repeats them and adds the rest.
CASE_KEYS = (
    "version",
    "workload",
    "dims",
    "n",
    "device",
    "repeats",
    "budget",
    "threads",
)


def _git(*args):
    return subprocess.run(
        ["git", "-C", REPO, *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _export(version, workdir):
    """Directory to put on PYTHONPATH for ``version``, and its commit."""
    if version == "current":
        try:
            commit = _git("describe", "--always", "--dirty", "--tags")
        except (subprocess.CalledProcessError, FileNotFoundError):
            commit = "unknown"
        return REPO, commit
    target = os.path.join(workdir, version)
    os.makedirs(target)
    archive = subprocess.run(
        ["git", "-C", REPO, "archive", version, "bayesian_changepoint_detection"],
        capture_output=True,
        check=True,
    ).stdout
    subprocess.run(["tar", "-x", "-C", target], input=archive, check=True)
    return target, _git("rev-parse", "--short", f"{version}^{{commit}}")


def _cpu_name():
    if platform.system() == "Darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        except OSError:
            pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _load_average():
    """1, 5 and 15 minute load averages."""
    return [round(load, 2) for load in os.getloadavg()]


def _machine(threads):
    """What must be equal for two measurements to share a result file."""
    import numpy
    import torch

    return {
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "torch": torch.__version__,
        "torch_threads": threads or torch.get_num_threads(),
    }


def _environment(args):
    return {
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        **_machine(args.threads),
        "threads_pinned": args.threads is not None,
        "load_average": _load_average(),
        "device": args.device,
        "repeats": args.repeats,
        "budget_seconds": args.budget,
    }


def _run_case(case, pythonpath):
    env = dict(os.environ, PYTHONPATH=pythonpath)
    case = {**case, "load_average": _load_average()}
    probe = subprocess.run(
        [sys.executable, "-c", IMPORT_PROBE, case["version"]],
        capture_output=True,
        text=True,
        env=env,
        cwd=HERE,  # "-c" puts the working directory ahead of PYTHONPATH
    )
    if probe.returncode == 0:
        case.update(json.loads(probe.stdout.strip().splitlines()[-1]))
    completed = subprocess.run(
        [sys.executable, os.path.join(HERE, "_worker.py"), json.dumps(case)],
        capture_output=True,
        text=True,
        env=env,
    )
    if completed.returncode != 0:
        tail = completed.stderr.strip().splitlines()[-1:] or ["no output"]
        return {**case, "error": tail[0]}
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    expected = os.path.realpath(pythonpath)
    if not os.path.realpath(result["module_file"] or "").startswith(expected):
        return {**case, "error": f"imported {result['module_file']}, not {expected}"}
    return result


def run(args):
    versions = args.versions.split(",")
    for version in versions:
        if version != "current":
            try:
                _git("rev-parse", "--verify", "--quiet", f"{version}^{{commit}}")
            except subprocess.CalledProcessError:
                sys.exit(f"unknown version (not a git ref): {version}")
    report = {"environment": _environment(args), "versions": {}, "results": []}
    with tempfile.TemporaryDirectory() as workdir:
        paths = {}
        for version in versions:
            paths[version], commit = _export(version, workdir)
            report["versions"][version] = commit
        selected = args.workloads.split(",") if args.workloads else None
        for workload, dims, sizes, supported in SUITES[args.suite]:
            if selected and workload not in selected:
                continue
            for version in versions:
                if version not in supported and version in ALL_VERSIONS:
                    continue
                previous = None
                for n_obs in sizes:
                    case = {
                        "version": version,
                        "workload": workload,
                        "dims": dims,
                        "n": n_obs,
                        "device": "cpu" if version == "v0.4" else args.device,
                        "repeats": args.repeats,
                        "budget": args.budget,
                        "threads": args.threads,
                    }
                    if previous is not None and "times" in previous:
                        # The cost is at most O(n^2); skip sizes predicted to
                        # take longer than the budget for a single run.
                        predicted = (
                            min(previous["times"]) * (n_obs / previous["n"]) ** 2
                        )
                        if predicted > args.budget:
                            result = {**case, "skipped": f"predicted {predicted:.0f} s"}
                            report["results"].append(result)
                            print(_line(result), flush=True)
                            continue
                    result = _run_case(case, paths[version])
                    report["results"].append(result)
                    print(_line(result), flush=True)
                    if "times" in result:  # extrapolate from the last success
                        previous = result
    return report


def disturbed(result, spread, other_cpu):
    """Whether the timed runs disagree or shared the machine.

    True when the slowest run took more than ``spread`` times the fastest, or
    when other processes kept more than ``other_cpu`` cores busy during the
    median run.
    """
    if max(result["times"]) / min(result["times"]) > spread:
        return True
    return median(result.get("other_cpu") or [0.0]) > other_cpu


def rerun(report, spread, other_cpu, run_case, save):
    """Measure the ``disturbed`` cases again, in place.

    The new measurement replaces the old one whichever is faster, and keeps it
    under ``"superseded"``, so the file shows every run that was made.
    ``save`` is called after each case, so an interruption loses only one.
    """
    for i, old in enumerate(report["results"]):
        if "times" not in old or not disturbed(old, spread, other_cpu):
            continue
        case = {key: old[key] for key in CASE_KEYS}
        new = run_case(case)
        print(_line(new), flush=True)
        if "times" in new:
            earlier = old.pop("superseded", [])
            report["results"][i] = {**new, "superseded": [*earlier, old]}
            save()


def _rerun_file(path, spread, other_cpu):
    with open(path) as f:
        report = json.load(f)
    threads = report["results"][0]["threads"]
    for key, value in _machine(threads).items():
        if value != report["environment"][key]:
            measured = report["environment"][key]
            sys.exit(f"{key} is now {value}, but {path} measured {measured}")
    with tempfile.TemporaryDirectory() as workdir:
        paths = {}
        for version, commit in report["versions"].items():
            if commit.endswith("-dirty"):
                sys.exit(f"{path} measured uncommitted changes ({commit})")
            paths[version], now = _export(version, workdir)
            if now != commit:
                sys.exit(f"{version} is now {now}, but {path} measured {commit}")
        rerun(
            report,
            spread,
            other_cpu,
            lambda case: _run_case(case, paths[case["version"]]),
            lambda: _write(report, path),
        )
    return report


def _write(report, path):
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
        f.write("\n")


def _line(result):
    head = f"{result['workload']:>9} d={result['dims']} n={result['n']:>6} {result['version']:>8}"
    if "skipped" in result:
        return f"{head}  skipped ({result['skipped']})"
    if "error" in result:
        return f"{head}  error: {result['error']}"
    times = result["times"]
    return (
        f"{head}  median {median(times):8.3f} s  (min {min(times):.3f}, "
        f"max {max(times):.3f}, runs {len(times)})  F1 {result['f1']:.2f}"
    )


def _cell(result):
    if result is None:
        return ""
    if "skipped" in result:
        return "skipped"
    if "error" in result:
        return "error"
    seconds = median(result["times"])
    text = f"{seconds:.3g} s" if seconds >= 0.01 else f"{seconds * 1e3:.2g} ms"
    return f"{text} (F1 {result['f1']:.2f})"


def _threads(env):
    """``torch_threads`` and, where the file records it, who chose it."""
    if "threads_pinned" not in env:  # files before 2026-12-29
        return f"{env['torch_threads']} threads"
    origin = "--threads" if env["threads_pinned"] else "PyTorch's default"
    plural = "" if env["torch_threads"] == 1 else "s"
    return f"{env['torch_threads']} thread{plural} ({origin})"


def _import_lines(report):
    """Import time per version, over one fresh process per case."""
    lines = []
    for version in report["versions"]:
        probes = [
            r
            for r in report["results"]
            if r["version"] == version and "import_seconds" in r
        ]
        if not probes:
            continue
        total = [r["import_seconds"] for r in probes]
        line = (
            f"- {version}: import in a fresh process {median(total):.2f} s "
            f"({min(total):.2f} to {max(total):.2f}, {len(total)} processes)"
        )
        torch_part = [r["import_torch_seconds"] for r in probes]
        if None not in torch_part:
            line += f", of which `import torch` {median(torch_part):.2f} s"
        lines.append(line + ".")
    return [*lines, ""] if lines else []


def _latency_lines(rows):
    """Per-observation latency of the streaming cases that recorded it."""
    rows = [r for r in rows if "latency_us" in r]
    if not rows:
        return []
    lines = [
        "Per observation, median over the runs of each run's percentile:",
        "",
        "| n | version | p50 | p95 | p99 | observations per second |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        cells = [
            f"{median(run[p] for run in r['latency_us']):.0f} µs"
            for p in ("p50", "p95", "p99")
        ]
        rate = f"{median(r['observations_per_second']):,.0f}"
        lines.append(
            "| " + " | ".join([f"{r['n']:,}", r["version"], *cells, rate]) + " |"
        )
    return [*lines, ""]


def markdown(report):
    """One table per workload: sizes down, versions across."""
    env = report["environment"]
    lines = [
        f"Measured {env['date']} on {env['cpu']} ({env['platform']}), "
        f"Python {env['python']}, torch {env['torch']}, "
        f"{_threads(env)}, device `{env['device']}`. "
        "Median wall-clock time of the detector call; F1 against the true "
        "changepoints with a margin of 5 observations.",
        "",
        *_import_lines(report),
    ]
    versions = list(report["versions"])
    keys = []
    for r in report["results"]:
        key = (r["workload"], r["dims"])
        if key not in keys:
            keys.append(key)
    for workload, dims in keys:
        rows = [
            r
            for r in report["results"]
            if (r["workload"], r["dims"]) == (workload, dims)
        ]
        present = [v for v in versions if any(r["version"] == v for r in rows)]
        lines.append(f"**{workload}, {dims}-D**")
        lines.append("")
        header = ["n"] + [f"{v} (`{report['versions'][v]}`)" for v in present]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        for n_obs in sorted({r["n"] for r in rows}):
            cells = [f"{n_obs:,}"]
            for v in present:
                match = [r for r in rows if r["n"] == n_obs and r["version"] == v]
                cells.append(_cell(match[0] if match else None))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.extend(_latency_lines(rows))
        if workload != "offline" and any(r.get("mps_hidden") for r in rows):
            lines.append(
                "- v1.0.0 was timed with MPS hidden: on a machine with MPS its "
                'online detector crashes even with `device="cpu"` (fixed in 1.1.0).'
            )
        errors = sorted({(r["version"], r["error"]) for r in rows if "error" in r})
        for version, error in errors:
            lines.append(f"- {version} error: `{error}`")
        if errors:
            lines.append("")
    return "\n".join(lines)


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--suite", choices=sorted(SUITES), default="full")
    parser.add_argument("--versions", default=",".join(ALL_VERSIONS))
    parser.add_argument("--device", default="cpu", help="cpu, mps, cuda (not v0.4)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--budget", type=float, default=300.0, help="seconds per case (soft)"
    )
    parser.add_argument(
        "--threads",
        type=_positive_int,
        default=None,
        help="torch intra-op threads (default: PyTorch's own choice)",
    )
    parser.add_argument(
        "--workloads",
        help="comma-separated subset: offline, marginals, online, streaming",
    )
    parser.add_argument("--output", help="write the JSON report here")
    parser.add_argument("--report", help="print the Markdown tables of a saved report")
    parser.add_argument(
        "--rerun",
        metavar="REPORT",
        help="measure again, in place, the cases of a saved report whose slowest "
        "run took more than --spread times the fastest, or during which other "
        "processes used more than --other-cpu cores. Every other setting comes "
        "from the report",
    )
    parser.add_argument("--spread", type=float, default=1.25)
    parser.add_argument("--other-cpu", type=float, default=0.3)
    args = parser.parse_args()

    if args.report:
        with open(args.report) as f:
            print(markdown(json.load(f)))
        return
    if args.rerun and args.output:
        parser.error("--rerun writes to its own file; copy it first, drop --output")
    if args.rerun:
        report = _rerun_file(args.rerun, args.spread, args.other_cpu)
    else:
        report = run(args)
        if args.output:
            _write(report, args.output)
    print()
    print(markdown(report))


if __name__ == "__main__":
    main()
