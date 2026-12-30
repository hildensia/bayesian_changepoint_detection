"""
The benchmark driver (``benchmarks/performance.py``), its worker and the
profiler script: what a result file records, that older result files still
print, and how samples and step times are read.
"""

import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import pytest

BENCHMARKS = os.path.join(os.path.dirname(__file__), os.pardir, "benchmarks")
sys.path.insert(0, os.path.abspath(BENCHMARKS))
import _worker  # noqa: E402
import performance  # noqa: E402
import profile_detectors  # noqa: E402

pytestmark = pytest.mark.behavior

RESULT_FILES = sorted(
    path
    for path in glob.glob(os.path.join(BENCHMARKS, "results", "*.json"))
    if "tcpd" not in path and "rust-backend" not in path  # other scripts wrote them
)


def _streaming_case(**overrides):
    case = {
        "version": "current",
        "workload": "streaming",
        "dims": 1,
        "n": 500,
        "device": "cpu",
        "repeats": 2,
        "budget": 60.0,
        "threads": 1,
    }
    return {**case, **overrides}


@pytest.mark.parametrize("path", RESULT_FILES, ids=os.path.basename)
def test_saved_reports_print(path):
    with open(path) as f:
        report = json.load(f)
    text = performance.markdown(report)
    timed = [r for r in report["results"] if "times" in r]
    assert timed
    assert text.count("(F1 ") == len(timed)


def test_case_records_import_latency_and_threads():
    result = performance._run_case(_streaming_case(), performance.REPO)
    assert "error" not in result, result
    assert 0 < result["import_torch_seconds"] < result["import_seconds"]
    assert len(result["load_average"]) == 3
    assert result["torch_threads"] == 1
    if sys.platform == "linux":
        assert len(result["other_cpu"]) == 2
        assert all(0 <= cores <= os.cpu_count() + 1 for cores in result["other_cpu"])
    assert len(result["latency_us"]) == len(result["times"]) == 2
    for run, seconds, rate in zip(
        result["latency_us"], result["times"], result["observations_per_second"]
    ):
        assert 0 < run["p50"] <= run["p95"] <= run["p99"] <= run["max"]
        assert run["max"] < seconds * 1e6
        assert rate == pytest.approx(500 / seconds)


def test_latency_summary_reads_differences_of_the_clock():
    latency_us = np.arange(1, 101)
    clock_ns = np.concatenate([[7], 7 + 1000 * np.cumsum(latency_us)])
    summary = _worker.latency_summary(clock_ns)
    assert summary["p50"] == pytest.approx(50.5)
    assert summary["p95"] == pytest.approx(95.05)
    assert summary["p99"] == pytest.approx(99.01)
    assert summary["max"] == 100


def _report(results, **environment):
    return {
        "environment": {
            "date": "2026-12-29T00:00:00+00:00",
            "cpu": "cpu",
            "platform": "platform",
            "python": "3",
            "torch": "2",
            "torch_threads": 1,
            "device": "cpu",
            **environment,
        },
        "versions": {"current": "abc1234"},
        "results": results,
    }


def test_report_prints_import_latency_and_thread_origin():
    latency = {"p50": 400.0, "p95": 500.0, "p99": 600.0, "max": 9000.0}
    result = _streaming_case(
        times=[1.0, 1.1],
        f1=1.0,
        import_seconds=3.0,
        import_torch_seconds=2.9,
        latency_us=[latency, latency],
        observations_per_second=[2500.0, 2500.0],
    )
    text = performance.markdown(_report([result], threads_pinned=True))
    assert "1 thread (--threads)" in text
    assert "import in a fresh process 3.00 s" in text
    assert "`import torch` 2.90 s" in text
    assert "| 500 | current | 400 µs | 500 µs | 600 µs | 2,500 |" in text
    default = _report([result], threads_pinned=False, torch_threads=2)
    assert "2 threads (PyTorch's default)" in performance.markdown(default)


def test_rerun_replaces_only_disturbed_cases_and_keeps_the_old_runs():
    tight = _streaming_case(times=[1.0, 1.1], f1=1.0)
    wide = _streaming_case(n=700, times=[1.0, 2.0], f1=1.0)
    skipped = _streaming_case(n=800, skipped="predicted 900 s")
    shared = _streaming_case(n=900, times=[1.0, 1.1], f1=1.0, other_cpu=[0.1, 2.0])
    report = _report([tight, wide, skipped, shared])
    before = copy.deepcopy(report)
    asked = []

    def run_case(case):
        asked.append(case)
        return {**case, "times": [3.0, 3.1], "f1": 1.0}

    saves = []
    performance.rerun(report, 1.25, 0.3, run_case, lambda: saves.append(len(asked)))
    assert saves == [1, 2]
    assert asked == [_streaming_case(n=700), _streaming_case(n=900)]
    assert report["results"][0] == before["results"][0]
    assert report["results"][2] == before["results"][2]
    assert report["results"][1]["times"] == [3.0, 3.1]
    assert report["results"][1]["superseded"] == [wide]
    assert report["results"][3]["superseded"] == [shared]


@pytest.mark.parametrize(
    "environment, commit, message",
    [
        ({"torch": "0.0"}, None, "torch is now"),
        ({"cpu": "another"}, None, "cpu is now"),
        ({}, "abc1234-dirty", "uncommitted changes"),
        ({}, "abc1234", "current is now"),
    ],
)
def test_rerun_refuses_another_environment(tmp_path, environment, commit, message):
    wide = _streaming_case(times=[1.0, 2.0], f1=1.0)
    report = _report([wide], **{**performance._machine(1), **environment})
    if commit:
        report["versions"]["current"] = commit
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    with pytest.raises(SystemExit, match=message):
        performance._rerun_file(str(path), 1.25, 0.3)
    assert json.loads(path.read_text()) == report


def test_threads_must_be_positive():
    assert performance._positive_int("1") == 1
    with pytest.raises(argparse.ArgumentTypeError):
        performance._positive_int("0")


def test_stacks_are_sorted_by_the_call_below_the_last_python_line():
    outer = "online_changepoint_detection (models.py:10);pdf (likelihoods.py:20)"
    loop = "at::native::mul (libtorch_cpu.so);c10::function_ref<void (char**, long)>"
    lines = [
        f"{outer};{loop} 4",
        f"{outer};at::empty (libtorch_cpu.so);malloc (libc.so.6) 3",
        f"{outer};at::TensorIteratorBase::build (libtorch_cpu.so) 2",
        f"{outer};_PyEval_Vector (python3.12) 1",
        # The kernel belongs to a caller of Python code, not to this sample.
        f"{loop};{outer};PyObject_Call (python3.12) 1",
        "score (workloads.py:5);malloc (libc.so.6) 9",
    ]
    categories, source_lines = profile_detectors.read_stacks(
        lines, "online_changepoint_detection"
    )
    assert categories == {
        "kernel arithmetic": 4,
        "allocation": 3,
        "tensor overhead": 2,
        "Python interpreter": 2,
    }
    assert source_lines == {"pdf (likelihoods.py:20)": 11}


def test_step_fit_recovers_the_fixed_cost_and_ignores_interruptions():
    run_lengths = np.arange(1, 2001)
    elapsed = 250_000 + 70.0 * run_lengths
    elapsed[::40] += 5e6
    fixed, slope = profile_detectors.fit_steps(run_lengths, elapsed)
    assert fixed == pytest.approx(250_000, rel=1e-2)
    assert slope == pytest.approx(70.0, rel=1e-2)


@pytest.mark.parametrize("max_run_length, longest", [(None, 500), (10, 11)])
def test_step_times_cover_every_observation_but_the_last(max_run_length, longest):
    lengths, elapsed = profile_detectors._step_times("streaming", 501, max_run_length)
    assert len(lengths) == len(elapsed) == 500
    assert lengths.max() == longest
    assert (elapsed > 0).all()
