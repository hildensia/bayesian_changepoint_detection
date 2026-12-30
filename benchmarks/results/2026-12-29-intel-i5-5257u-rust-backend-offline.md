# The Rust backend of the offline functions against Torch on an Intel i5-5257U

Through the public Python API, `backend="rust"` is 4.8 to 11 times as fast as
`backend="torch"` for the tables of `offline_changepoint_detection`, and 3.2 to
6.4 times as fast for `offline_changepoint_marginals`. Both backends detect the
same changepoints in every timed run. The table is bound by memory traffic
through the transition matrix, and the marginals by the scalar `log` and `exp`
of the C math library.

The claim before the measurement was a speedup of at least 3 for the table at
1,000 points, at least 2.5 at 2,000 points, and at least 5 for the marginals at
every size. The table claims hold. The marginals claim holds at 1,000 points
and fails at 2,000 and 4,000 points, where the speedups are 4.4 and 3.2. One
unrecorded run of each case in a single process came before the claim was
tested, during development.

The baseline profile put the ceiling for the table at 2.7 times "at today's
arithmetic". The Rust table does less arithmetic than Torch, so that ceiling
does not apply to it. It keeps the constants of the likelihood in a table by
segment length, skips the half of the transition matrix that is zero, and adds
the blocks of a row without a logarithm per entry.

## Timings

These are medians of 7 runs, with the fastest and the slowest run in
parentheses. The speedup is the median of the ratios within each round.

| Workload | Points | Torch | Rust | Speedup | F1 |
|---|---|---|---|---|---|
| `offline_changepoint_detection` | 500 | 253 ms (250 to 324) | 22.9 ms (22.4 to 32.3) | 11.0 (10.0 to 11.5) | 0.80 |
| `offline_changepoint_detection` | 1,000 | 641 ms (623 to 652) | 92.3 ms (91.1 to 98.6) | 6.9 (6.3 to 7.2) | 1.00 |
| `offline_changepoint_detection` | 2,000 | 1.80 s (1.75 to 1.84) | 0.382 s (0.367 to 0.388) | 4.8 (4.6 to 4.9) | 1.00 |
| `offline_changepoint_marginals` | 1,000 | 271 ms (268 to 282) | 42.1 ms (41.0 to 55.7) | 6.4 (5.0 to 6.7) | 1.00 |
| `offline_changepoint_marginals` | 2,000 | 659 ms (642 to 717) | 149 ms (148 to 203) | 4.4 (3.3 to 4.8) | 1.00 |
| `offline_changepoint_marginals` | 4,000 | 1.78 s (1.76 to 1.80) | 0.553 s (0.547 to 0.577) | 3.2 (3.1 to 3.3) | 1.00 |

The speedup falls as the series grows. The time of Rust grows with the square
of the length at every size. Torch spends part of its time on the fixed cost of
each tensor operation, which grows with the length only, so its time grows more
slowly.

## Memory

| Workload | Points | Torch, peak RSS | Rust, peak RSS | Torch, increase | Rust, increase |
|---|---|---|---|---|---|
| `offline_changepoint_detection` | 500 | 264 MiB | 250 MiB | 13.6 MiB | 3.9 MiB |
| `offline_changepoint_detection` | 1,000 | 304 MiB | 265 MiB | 53.5 MiB | 19.1 MiB |
| `offline_changepoint_detection` | 2,000 | 464 MiB | 322 MiB | 214 MiB | 76.1 MiB |
| `offline_changepoint_marginals` | 1,000 | 249 MiB | 245 MiB | 0.3 MiB | 0 MiB |
| `offline_changepoint_marginals` | 2,000 | 268 MiB | 246 MiB | 19.9 MiB | 0 MiB |
| `offline_changepoint_marginals` | 4,000 | 346 MiB | 246 MiB | 97.4 MiB | 0.1 MiB |

The increase is over the memory of the process after its warm-up on 40 points.
The tables `P` and `Pcp` that both backends return take `16 n^2` bytes, 61 MiB
at 2,000 points. Rust adds the transition matrix stored from its diagonal on,
`4 n^2` bytes. Torch adds two more full matrices and temporaries. For the marginals,
Rust keeps no likelihood between its two passes, and Torch keeps `4 n^2` bytes.

## Where the Rust time goes

Medians of 7 runs in one process. The kernel is the call of the extension with
the prior already a table of numbers.

| | 1,000 points | 2,000 points |
|---|---|---|
| Marginals, kernel | 30.6 ms | 127 ms |
| Marginals, the public function | 42.0 ms | 152 ms |
| Table, kernel, memory already mapped | 73.0 ms | 354 ms |
| Table, the public function | 91.4 ms | 424 ms |
| The prior, one Python call per length | 11.2 ms | 22.4 ms |

The public function calls `prior_function` once per segment length, as Torch
does. With `const_prior` each call builds a tensor, and the loop is 27% of the
marginals at 1,000 points. It is the largest cost outside the kernel, and it is
the same on both backends.

The marginals kernel evaluates each of the `n^2 / 2` segments twice, at about
30 ns per evaluation. A sampling profile at 2,000 points puts 15% of the samples
in the code of the kernel and 8% in `exp`. The other 77% fall in addresses of
the C library that the profiler did not name. The only other library functions
that the kernel calls in its loops are `log` and `log1p`, so we read those
samples as the two logarithms. The kernel calls all three functions one value at
a time.

The table kernel at 2,000 points takes 354 ms. Its backward pass is half of the
marginals kernel, about 64 ms. The other 290 ms are the 182 rows of `Pcp` that
have mass above `exp(-1000)`. Each row reads the transition matrix once, 16 MiB
at this size, so the rows read 2.9 GiB in 0.29 s. The profile puts 79% of the
samples in the code of the kernel, which is the product loop, and 10% in `exp`.
The limiter is therefore the rate at which memory delivers the matrix, about
10 GiB per second. The profile ran while other processes were active, so read
its shares as approximate. We did not try a kernel that computes several
logarithms per instruction, or a narrower matrix.

## Agreement

This is the largest difference of a log value between the backends, over every
finite entry. The same entries are finite on both.

| Points | `Q` | `P` | `Pcp` | Marginals | Entries of `Pcp` below `exp(-745)` |
|---|---|---|---|---|---|
| 500 | 8.0e-13 | 6.8e-13 | 1.3e-12 | 2.3e-13 | 18,365 of 77,472 |
| 1,000 | 2.7e-12 | 1.1e-12 | 3.4e-12 | 4.5e-13 | 46,219 of 171,045 |
| 2,000 | 2.5e-11 | 2.7e-12 | 2.6e-11 | 1.8e-12 | 98,645 of 349,164 |
| 4,000 | | | | 2.7e-12 | |

At 2,000 points `Q[0]` is -2,883, so 2.5e-11 is 9e-15 of the value. The table at
4,000 points was not compared. The Torch table needs about 770 MiB there, more
than the free memory of this machine. `cargo test` compares the Rust kernel with independent
references, and `rust/README.md` lists those differences.

## Conditions

- **Hardware.** Intel Core i5-5257U, 2 cores, 4 hardware threads, 8 GB of RAM.
  Frequency scaling and turbo were on.
- **Software.** Linux 7.3.6, Python 3.12.14, torch 2.16.0+cpu, NumPy 2.6.0, rustc
  1.99.1. The code is commit `b9ad203`. Documentation files had uncommitted
  changes, which is why the JSON file says `-dirty`. The extension is a release
  build.
- **Threads.** 1 on every side.
- **Precision.** float64 input and float64 recursions on both backends.
- **Model.** The default `offline_likelihoods.StudentT` and
  `const_prior(p=1 / (n + 1))`, on the series of `benchmarks/workloads.py`.
- **Runs.** Each run is a new process with a warm-up on 40 points. The sides
  alternate, and their order rotates in each round.

Other sessions used the machine during the measurement. A round counts only if
other processes used less than 0.3 cores during each of its runs. 45 more rounds
did not count for this reason, and the JSON file keeps them under `discarded`.
For each workload and size, every run that counts detects the same
changepoints. The file has 174 runs.

To repeat the measurements, build the extension as `rust/README.md` says. Then
run these commands from the repository root:

```bash
python benchmarks/rust_backend.py run --workloads offline,marginals --rounds 7 --output <file>.json
python benchmarks/rust_backend.py breakdown --workloads offline,marginals --rounds 7
python benchmarks/rust_backend.py agreement --workloads offline,marginals
```
