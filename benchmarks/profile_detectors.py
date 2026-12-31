"""
Name what limits a detector: kernel arithmetic, tensor overhead or Python.

Profilers slow the detectors down, so nothing printed here is a benchmark
result; timings come from ``performance.py``. Three views of one workload, on
the data and parameters of ``performance.py``::

    python benchmarks/profile_detectors.py steps --workload online --n 5000
    python benchmarks/profile_detectors.py ops --workload online --n 1000
    python benchmarks/profile_detectors.py stacks online.folded --within online_changepoint_detection

``steps`` runs without a profiler: it reads the clock once per observation and
fits ``time = fixed + slope * run lengths held``. ``fixed`` is what a step costs
however little arithmetic it does, ``slope`` the cost of the arithmetic.
``ops`` counts the operator calls and tensor allocations with PyTorch's
profiler. ``stacks`` sorts the samples of a py-spy recording by what the
process was doing; ``benchmarks/README.md`` has the command that makes one.
"""

import argparse
import os
import re
import sys
import time
from collections import Counter
from functools import partial

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

import bayesian_changepoint_detection as bcpd
from bayesian_changepoint_detection import online_likelihoods as onl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _worker import STREAMING_SEGMENT, _runner  # noqa: E402
from workloads import make_data  # noqa: E402

WORKLOADS = ("online", "streaming", "offline", "marginals")

# Native frames that are the arithmetic itself: the loop body TensorIterator
# calls, the vector math libraries, the kernels that run their own loop, and
# the block copies and fills.
KERNEL = re.compile(
    r"function_ref<void \(char\*\*"
    r"|Sleef_|gammafk|mkl_(vml|blas)|lgamma[fl]?(_r)? \(libm"
    r"|cpublas::|gemm|logcumsumexp_cpu_kernel|cumsum_cpu_kernel|cascade_sum"
    r"|mem(cpy|move|set)"
)
ALLOCATION = re.compile(
    r"\b(malloc|free|cfree|calloc|realloc|posix_memalign|operator new|operator delete"
    r"|_int_malloc|_int_free|malloc_consolidate|mmap|munmap|madvise)\b"
    r"|alloc_cpu|free_cpu|DefaultCPUAllocator"
)
PYTHON_SOURCE = re.compile(r"\.py(:\d+)?\)$")
TORCH = re.compile(r"libtorch|libc10|torch::|at::|c10::")


def classify(stack):
    """What a sampled stack (outermost frame first) was doing.

    Only the frames below the innermost Python source line count: they are the
    call that line was making.
    """
    native = []
    for frame in reversed(stack):
        if PYTHON_SOURCE.search(frame):
            break
        native.append(frame)
    if any(KERNEL.search(frame) for frame in native):
        return "kernel arithmetic"
    if any(ALLOCATION.search(frame) for frame in native):
        return "allocation"
    if any(TORCH.search(frame) for frame in native):
        return "tensor overhead"
    return "Python interpreter"


def read_stacks(lines, within):
    """Samples per category and per innermost source line, under ``within``.

    ``lines`` are py-spy's raw format, ``frame;frame;... count``. Only stacks
    with a call to the Python function ``within`` count.
    """
    categories, source_lines = Counter(), Counter()
    for line in lines:
        text, count = line.rsplit(" ", 1)
        stack = text.split(";")
        if not any(frame.startswith(f"{within} (") for frame in stack):
            continue
        categories[classify(stack)] += int(count)
        python = [frame for frame in stack if PYTHON_SOURCE.search(frame)]
        source_lines[python[-1]] += int(count)
    return categories, source_lines


def fit_steps(run_lengths, nanoseconds):
    """``(fixed, slope)`` in nanoseconds of ``time = fixed + slope * length``.

    Fitted to the medians of 50 equal blocks, so interruptions do not count.
    """
    blocks = np.array_split(np.argsort(run_lengths, kind="stable"), 50)
    x = [np.median(run_lengths[block]) for block in blocks]
    y = [np.median(nanoseconds[block]) for block in blocks]
    slope, fixed = np.polyfit(x, y, 1)
    return fixed, slope


def _detector(max_run_length, hazard=None):
    """The detector of the streaming benchmark."""
    return bcpd.OnlineChangepointDetector(
        hazard or partial(bcpd.constant_hazard, STREAMING_SEGMENT),
        onl.StudentT(alpha=0.1, beta=0.1, kappa=1.0, mu=0.0),
        max_run_length=max_run_length,
    )


def _step_times(workload, n_obs, max_run_length):
    """Run lengths held and nanoseconds, per observation, of one run."""
    segment = STREAMING_SEGMENT if workload == "streaming" else None
    data, _ = make_data(n_obs, segment_length=segment)
    x = torch.as_tensor(data)
    clock = []

    def hazard(run_lengths):  # called once per observation
        clock.append((run_lengths.numel(), time.perf_counter_ns()))
        return bcpd.constant_hazard(segment or n_obs / 4, run_lengths)

    if workload == "online":
        likelihood = onl.StudentT(alpha=0.1, beta=0.1, kappa=1.0, mu=0.0)
        bcpd.online_changepoint_detection(x, hazard, likelihood)
    else:
        detector = _detector(max_run_length, hazard)
        for value in x:
            detector.update(value)
            _ = detector.map_run_length
    lengths, stamps = np.array(clock).T
    return lengths[:-1], np.diff(stamps)


def steps(args):
    if args.workload not in ("online", "streaming"):
        sys.exit("steps: the offline detectors have no per-observation step")
    if args.workload == "online" and args.max_run_length is not None:
        sys.exit("steps: only streaming takes --max-run-length")
    if args.workload == "streaming" and args.n < STREAMING_SEGMENT:
        sys.exit(f"steps: streaming needs --n of at least {STREAMING_SEGMENT}")
    _step_times(args.workload, 500, args.max_run_length)
    runs = [
        _step_times(args.workload, args.n, args.max_run_length)
        for _ in range(args.repeats)
    ]
    lengths = runs[0][0]
    fits = []
    for _, elapsed in runs:
        if lengths[-1] > lengths[0] + 50 and args.max_run_length is None:
            fits.append(fit_steps(lengths, elapsed))
    per_step = [elapsed.mean() / 1e3 for _, elapsed in runs]
    print(
        f"mean {np.median(per_step):.0f} µs per observation, "
        f"{min(per_step):.0f} to {max(per_step):.0f} over {len(runs)} runs; "
        f"{lengths.mean():.0f} run lengths held on average"
    )
    if fits:
        fixed, slope = np.median(fits, axis=0)
        arithmetic = slope * lengths.mean()
        low, high = np.min(fits, axis=0), np.max(fits, axis=0)
        print(
            f"fit: fixed {fixed / 1e3:.0f} µs ({low[0] / 1e3:.0f} to "
            f"{high[0] / 1e3:.0f}) + {slope:.1f} ns ({low[1]:.1f} to {high[1]:.1f}) "
            f"per run length held; fixed share {fixed / (fixed + arithmetic):.0%}"
        )


def _profiled_call(workload, n_obs):
    """The call to profile, over ``n_obs`` observations, after a warm-up.

    The profiler's event log grows with every operator call. For streaming,
    the detector therefore reaches its bound of 1,000 before the profiler
    starts, and only the next ``n_obs`` observations are recorded.
    """
    if workload == "streaming":
        filled = 1100
        data, _ = make_data(filled + n_obs, segment_length=STREAMING_SEGMENT)
        x = torch.as_tensor(data)
        detector = _detector(max_run_length=1000)
        for value in x[:filled]:
            detector.update(value)

        def update():
            for value in x[filled:]:
                detector.update(value)
                _ = detector.map_run_length

        return update
    data, _ = make_data(n_obs)
    clock_ns = np.zeros(n_obs + 1, dtype=np.int64)
    run = _runner("current", workload, "cpu", n_obs, 1, clock_ns)
    run(data[:40])
    return partial(run, data)


def ops(args):
    call = _profiled_call(args.workload, args.n)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        call()
    events = prof.profiler.kineto_results.events()
    allocated = [e.nbytes() for e in events if e.name() == "[memory]"]
    allocated = [size for size in allocated if size > 0]
    table = prof.key_averages()
    calls = sum(row.count for row in table if row.key.startswith("aten::"))
    total = sum(row.self_cpu_time_total for row in table)
    print(
        f"per observation: {calls / args.n:.0f} operator calls, "
        f"{len(allocated) / args.n:.1f} tensor allocations, "
        f"{sum(allocated) / args.n / 1024:.1f} KiB allocated"
    )
    print("largest operators by self time under the profiler, calls per observation:")
    for row in sorted(table, key=lambda r: -r.self_cpu_time_total)[: args.top]:
        share = row.self_cpu_time_total / total
        print(f"  {share:5.1%}  {row.count / args.n:6.2f}  {row.key}")


def stacks(args):
    with open(args.file) as f:
        categories, source_lines = read_stacks(f, args.within)
    total = sum(categories.values())
    if not total:
        sys.exit(f"no sample inside {args.within}() in {args.file}")
    print(f"{total} samples inside {args.within}()")
    for counts in (categories, source_lines):
        print()
        for name, count in counts.most_common(args.top):
            print(f"  {count / total:5.1%}  {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    views = parser.add_subparsers(required=True)
    for view in (steps, ops):
        sub = views.add_parser(view.__name__)
        sub.add_argument("--workload", choices=WORKLOADS, required=True)
        sub.add_argument("--n", type=int, required=True)
        sub.add_argument("--threads", type=int, default=1)
        sub.set_defaults(view=view)
        if view is steps:
            sub.add_argument("--repeats", type=int, default=5)
            sub.add_argument("--max-run-length", type=int)
        else:
            sub.add_argument("--top", type=int, default=20)
    sub = views.add_parser("stacks")
    sub.add_argument("file", help="py-spy record --native --format raw")
    sub.add_argument("--within", required=True, help="Python function to look inside")
    sub.add_argument("--top", type=int, default=20)
    sub.set_defaults(view=stacks)
    args = parser.parse_args()
    if "threads" in args:
        torch.set_num_threads(args.threads)
    args.view(args)


if __name__ == "__main__":
    main()
