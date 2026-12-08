"""
Does hyperparameter learning help, and what does it cost?

    python benchmarks/learning.py --gain             # held-out evidence and F1
    python benchmarks/learning.py --cost             # fit time and memory vs T
    python benchmarks/learning.py --gain --cost --output benchmarks/results/<file>.json
    python benchmarks/learning.py --report benchmarks/results/<file>.json

Gain. For each seed, a training and a test series are drawn independently
from the same source; ``fit_online_hyperparameters`` is run on the training
series (``StudentT``, starting from the library defaults); the test series
is scored with the default and the fitted settings (and, where the source
is the model itself, the true settings). Scores: held-out log evidence per
observation (``online_log_evidence``; higher is better) and F1 with a
margin of 5 (``metrics.f_measure``) of the MAP segmentation
(``viterbi_changepoints``) against the true segment starts. Sources:

- ``model``: drawn from the online model, with a changepoint after each
  observation with probability 1/50 and per segment a precision
  ``tau ~ Gamma(3, 6)``, a mean ``~ N(10, 1/(0.02 tau))`` and observations
  ``~ N(mean, 1/tau)``; the defaults are far from these values;
- ``workload``: the timing workload of ``performance.py`` (100-point
  segments with means cycling through 0, 2, -1, 1.5 and unit noise), not
  drawn from any prior.

Cost. For each ``T`` a fresh process draws a ``model`` series, warms up on
40 points, then times one evidence-and-gradient evaluation (median of 3),
one full fit, and one ``online_changepoint_detection`` call (float32, the
detector as users run it) on the same series, and records the increase of
the peak resident set size (``ru_maxrss``) over its value after the
warm-up. The fit time is one run: its iteration count varies with the data.
"""

import argparse
import datetime
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics import f_measure  # noqa: E402
from workloads import make_data  # noqa: E402

import bayesian_changepoint_detection as bcd  # noqa: E402
from bayesian_changepoint_detection import online_likelihoods  # noqa: E402

MODEL = {"lam": 50.0, "alpha": 3.0, "beta": 6.0, "kappa": 0.02, "mu": 10.0}
DEFAULT_LAM = 100.0  # the online timing workload uses constant_hazard(n / 4)


def sample_model(seed, n_obs, lam, alpha, beta, kappa, mu):
    """``(data, segment starts after the first)`` drawn from the model."""
    rng = np.random.default_rng(seed)
    data, starts = [], []
    while len(data) < n_obs:
        if data:
            starts.append(len(data))
        tau = rng.gamma(alpha, 1 / beta)
        mean = rng.normal(mu, 1 / math.sqrt(kappa * tau))
        while True:
            data.append(rng.normal(mean, 1 / math.sqrt(tau)))
            if len(data) >= n_obs or rng.random() < 1 / lam:
                break
    return np.array(data), starts


def draw(source, seed, n_obs):
    if source == "model":
        return sample_model(seed, n_obs, **MODEL)
    return make_data(n_obs, seed=seed, segment_length=100)


def _viterbi_f1(data, truth, lam, hyperparameters):
    _, cps = bcd.viterbi_changepoints(
        torch.as_tensor(data),
        lambda r: bcd.constant_hazard(lam, r),
        online_likelihoods.StudentT(**hyperparameters, device="cpu"),
        device="cpu",
    )
    return f_measure({0: truth}, [int(c) for c in cps])


def _score(data, truth, lam, hyperparameters):
    evidence = bcd.online_log_evidence(
        data, online_likelihoods.StudentT, lam, **hyperparameters
    ).item()
    return {
        "evidence_per_obs": evidence / len(data),
        "f1": _viterbi_f1(data, truth, lam, hyperparameters),
    }


def gain(seeds, n_obs):
    defaults = {"alpha": 0.1, "beta": 0.1, "kappa": 1.0, "mu": 0.0}
    out = {}
    for source in ("model", "workload"):
        rows = []
        for seed in range(seeds):
            train, _ = draw(source, seed, n_obs)
            test, truth = draw(source, 10_000 + seed, n_obs)
            start = time.perf_counter()
            fit = bcd.fit_online_hyperparameters(
                train, online_likelihoods.StudentT, DEFAULT_LAM
            )
            row = {
                "seed": seed,
                "fit_seconds": time.perf_counter() - start,
                "fit": {"lam": fit.lam, **fit.hyperparameters},
                "converged": fit.converged,
                "iterations": fit.iterations,
                "default": _score(test, truth, DEFAULT_LAM, defaults),
                "fitted": _score(test, truth, fit.lam, fit.hyperparameters),
            }
            if source == "model":
                true = {k: v for k, v in MODEL.items() if k != "lam"}
                row["true"] = _score(test, truth, MODEL["lam"], true)
            rows.append(row)
            print(
                f"{source:8} seed {seed:2}  evidence/obs default "
                f"{row['default']['evidence_per_obs']:.3f} fitted "
                f"{row['fitted']['evidence_per_obs']:.3f}  F1 default "
                f"{row['default']['f1']:.3f} fitted {row['fitted']['f1']:.3f}",
                flush=True,
            )
        out[source] = rows
    return out


def _peak_rss_bytes():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024  # Linux: KiB


def cost_worker(n_obs):
    """One size, in this (fresh) process; prints a JSON line."""
    warm, _ = sample_model(1, 40, **MODEL)
    bcd.fit_online_hyperparameters(warm, online_likelihoods.StudentT, max_iter=3)
    data, _ = sample_model(0, n_obs, **MODEL)
    baseline = _peak_rss_bytes()

    times = []
    for _ in range(3):
        alpha = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
        start = time.perf_counter()
        bcd.online_log_evidence(
            data, online_likelihoods.StudentT, DEFAULT_LAM, alpha=alpha
        ).backward()
        times.append(time.perf_counter() - start)
    evaluation = sorted(times)[1]

    start = time.perf_counter()
    fit = bcd.fit_online_hyperparameters(data, online_likelihoods.StudentT)
    fit_seconds = time.perf_counter() - start
    peak = _peak_rss_bytes() - baseline

    detect = []
    for _ in range(3):
        start = time.perf_counter()
        bcd.online_changepoint_detection(
            torch.as_tensor(data, dtype=torch.float32),
            fit.hazard,
            fit.make_likelihood("cpu"),
            device="cpu",
        )
        detect.append(time.perf_counter() - start)
    print(
        json.dumps(
            {
                "n_obs": n_obs,
                "evaluation_seconds": evaluation,
                "fit_seconds": fit_seconds,
                "iterations": fit.iterations,
                "converged": fit.converged,
                "peak_rss_increase_bytes": peak,
                "detection_seconds": sorted(detect)[1],
            }
        )
    )


def cost(sizes):
    rows = []
    for n_obs in sizes:
        result = subprocess.run(
            [sys.executable, __file__, "--cost-worker", str(n_obs)],
            capture_output=True,
            text=True,
            check=True,
        )
        row = json.loads(result.stdout.strip().splitlines()[-1])
        rows.append(row)
        print(
            f"T={n_obs:5}  evaluation {row['evaluation_seconds']:.3f} s  fit "
            f"{row['fit_seconds']:.2f} s ({row['iterations']} it)  peak RSS "
            f"+{row['peak_rss_increase_bytes'] / 2**20:.0f} MiB  detection "
            f"{row['detection_seconds']:.3f} s",
            flush=True,
        )
    return rows


def _environment():
    try:
        commit = subprocess.run(
            ["git", "-C", HERE, "describe", "--always", "--dirty", "--tags"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "unknown"
    return {
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "library_commit": commit,
    }


def _mean_sd(values):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.3f} ± {values.std(ddof=1):.3f}"


def markdown(report):
    lines = []
    if "gain" in report:
        lines += [
            "| source | settings | held-out log evidence / obs | F1 (Viterbi) |",
            "|---|---|---|---|",
        ]
        for source, rows in report["gain"].items():
            for key in ("default", "fitted", "true"):
                if key not in rows[0]:
                    continue
                lines.append(
                    f"| {source} | {key} | "
                    f"{_mean_sd([r[key]['evidence_per_obs'] for r in rows])} | "
                    f"{_mean_sd([r[key]['f1'] for r in rows])} |"
                )
        lines.append("")
        for source, rows in report["gain"].items():
            better = sum(
                r["fitted"]["evidence_per_obs"] > r["default"]["evidence_per_obs"]
                for r in rows
            )
            f1_up = sum(r["fitted"]["f1"] > r["default"]["f1"] for r in rows)
            f1_down = sum(r["fitted"]["f1"] < r["default"]["f1"] for r in rows)
            lines.append(
                f"- {source}: fitted beats default on held-out evidence in "
                f"{better}/{len(rows)} seeds; F1 higher in {f1_up}, lower in "
                f"{f1_down}; median fit {np.median([r['fit_seconds'] for r in rows]):.2f} s"
            )
        lines.append("")
    if "cost" in report:
        lines += [
            "| T | evidence + gradient | fit | iterations | peak RSS increase | detection (float32) |",
            "|---|---|---|---|---|---|",
        ]
        for r in report["cost"]:
            lines.append(
                f"| {r['n_obs']} | {r['evaluation_seconds']:.3f} s | "
                f"{r['fit_seconds']:.2f} s | {r['iterations']} | "
                f"{r['peak_rss_increase_bytes'] / 2**20:.0f} MiB | "
                f"{r['detection_seconds']:.3f} s |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gain", action="store_true")
    parser.add_argument("--cost", action="store_true")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--n-obs", type=int, default=500)
    parser.add_argument("--sizes", default="250,500,1000,2000,4000")
    parser.add_argument("--output")
    parser.add_argument("--report")
    parser.add_argument("--cost-worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.cost_worker:
        cost_worker(args.cost_worker)
        return
    if args.report:
        with open(args.report) as f:
            print(markdown(json.load(f)))
        return
    if not (args.gain or args.cost):
        parser.error("choose --gain, --cost or --report")
    report = {"environment": _environment()}
    if args.gain:
        report["gain"] = gain(args.seeds, args.n_obs)
    if args.cost:
        report["cost"] = cost([int(s) for s in args.sizes.split(",")])
    print()
    print(markdown(report))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
