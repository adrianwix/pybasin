# Grouping

This benchmark times only the grouping step. pybasin's `HistogramClusterer.fit_predict` and `PairwiseComparisonClusterer.fit_predict` run against Attractors.jl's `group_features` with `GroupViaHistogram` and `GroupViaPairwiseComparison`, on the same feature matrix. Sampling, integration and feature extraction are not timed: they depend on the solver and would hide the grouping cost.

## Method

**Feature matrices.** One matrix per case, generated once by the Attractors.jl pipeline of the case study (Attractors.jl 1.38.4, Julia 1.12.6) and read by both languages as the identical `float64` values:

| Case | Initial conditions | Feature |
| --- | --- | --- |
| Hénon map | 100,000 uniform in [-2, 2]², seed 12444 | mean of 200 recorded states, `(200, 200)` for divergence |
| Magnetic pendulum | 100,000 uniform in [-2, 2]², zero velocity, seed 1234 | position at t = 500 (Vern9, `reltol = abstol = 1e-9`) |

Size N uses the first N rows. The bin edges and pairwise thresholds are those of the [Hénon map](https://adrianwix.github.io/pybasin/case-studies/henon-map/) and [magnetic pendulum](https://adrianwix.github.io/pybasin/case-studies/magnetic-pendulum/) case studies, with `rescale_features=False`.

**Histogram lookups.** Both libraries offer two ways to find a value's bin, and each is timed against its counterpart:

| Configuration | pybasin `HistogramClusterer` | Attractors.jl `FixedRectangularBinning` |
| --- | --- | --- |
| Search | `boundary_mode="searchsorted"` (pybasin's default) | `precise = true` (`searchsortedlast`) |
| Arithmetic | `boundary_mode="arithmetic"` | `precise = false` (Attractors.jl's default), `floor((x - lo) / step)` |

**Label check.** Before anything is timed, pybasin's labels at every case, grouper and size must equal the Attractors.jl labels, converted to zero-based numbering. One differing row stops the run with a non-zero exit status, and nothing is written or plotted. In the run below every label matched for all three configurations, on CPU and on CUDA.

**Timing.** One call per sample, collected for 2 s or 1,000 samples, whichever comes first:

- Attractors.jl: BenchmarkTools 1.6.3 (`evals = 1`, a discarded warm-up evaluation, garbage collection before the trial).
- pybasin: the same loop in Python (`gc.collect()`, one discarded warm-up call, at least 5 samples). The features are on the device before the clock starts. On CUDA, each sample synchronizes the device before the clock is read.

The first call at each point is timed separately and includes one-off costs such as Julia's JIT compilation of `group_features`.

**Threads.** The CPU runs pin 1 and 8 threads in both languages (`julia --threads`, `torch.set_num_threads`, `OMP_NUM_THREADS`). None of the Attractors.jl configurations runs threaded code inside `group_features`, so its two curves differ only by noise. The CUDA run uses 8 CPU threads.

**Host.** Intel Core i9-9900K (8 cores, 16 logical CPUs), NVIDIA GeForce RTX 2080 Ti, Ubuntu on WSL2, Python 3.12.3, torch 2.13.0+cu130, Julia 1.12.6, Attractors.jl 1.38.4. No other job ran on the machine during the timings; the 1-minute load average, which includes the benchmark's own previous step, was between 1.3 and 4.0 when each run started. Every results file in `packages/pybasin/benchmarks/grouping/results/` records the summary statistics of each point (minimum, quartiles, median, maximum, mean, sample count and first-call time), the machine, the library versions and the git commit. The individual sample times are written next to them in `raw_samples/`, which is not committed.

## Results

![Histogram grouping, searchsorted lookup](../../assets/benchmarks/grouping/histogram_searchsorted_grouping.png)

![Histogram grouping, arithmetic lookup](../../assets/benchmarks/grouping/histogram_arithmetic_grouping.png)

![Pairwise grouping](../../assets/benchmarks/grouping/pairwise_grouping.png)

Points are medians, bars the interquartile range. Median time per call in milliseconds:

| Grouper | Case | N | Attractors.jl, 1 / 8 threads | pybasin CPU, 1 / 8 threads | pybasin CUDA |
| --- | --- | ---: | ---: | ---: | ---: |
| Histogram, search | Hénon map | 1,000 | 0.041 / 0.044 | 0.31 / 0.35 | 1.10 |
| Histogram, search | Hénon map | 100,000 | 4.39 / 4.40 | 3.76 / 1.41 | 1.17 |
| Histogram, search | Magnetic pendulum | 1,000 | 0.047 / 0.046 | 0.31 / 0.39 | 1.04 |
| Histogram, search | Magnetic pendulum | 100,000 | 4.91 / 4.95 | 3.82 / 1.40 | 1.12 |
| Histogram, arithmetic | Hénon map | 1,000 | 0.0097 / 0.010 | 0.44 / 0.44 | 1.53 |
| Histogram, arithmetic | Hénon map | 100,000 | 0.72 / 0.74 | 2.82 / 1.48 | 1.63 |
| Histogram, arithmetic | Magnetic pendulum | 1,000 | 0.0097 / 0.010 | 0.45 / 0.47 | 1.51 |
| Histogram, arithmetic | Magnetic pendulum | 100,000 | 0.73 / 0.74 | 2.80 / 1.51 | 1.58 |
| Pairwise | Hénon map | 1,000 | 0.032 / 0.032 | 0.32 / 0.32 | 1.34 |
| Pairwise | Hénon map | 100,000 | 3.35 / 3.30 | 5.02 / 5.14 | 3.18 |
| Pairwise | Magnetic pendulum | 1,000 | 0.037 / 0.039 | 0.43 / 0.47 | 1.83 |
| Pairwise | Magnetic pendulum | 100,000 | 3.93 / 3.99 | 5.95 / 6.49 | 4.29 |

The results files hold every size from 1,000 to 100,000 rows and the minimum, quartiles, maximum and first-call time of every point.

## Findings

1. **Attractors.jl is faster at small N in every configuration.** At N = 1,000 it takes 0.01–0.05 ms per call; pybasin takes 0.3–0.5 ms on CPU and 1.0–1.8 ms on CUDA. Up to a few thousand rows these times hardly change with N: they are fixed per-call costs of pybasin, not per-row costs.
2. **With the searchsorted lookup, pybasin overtakes Attractors.jl from about 20,000 rows.** Attractors.jl's `precise = true` lookup costs about 44–49 ns per row. pybasin is faster from about 20,000 rows with 8 threads and from about 50,000 rows with 1 thread; at N = 100,000 it is 1.2–1.3× faster with 1 thread, 3.1–3.5× with 8 threads and 3.8–4.4× on CUDA.
3. **With the arithmetic lookup, Attractors.jl is faster at every size measured.** Its `precise = false` lookup costs about 7 ns per row, six times less than its own searchsorted lookup. At N = 100,000 pybasin is about 3.9× slower with 1 thread, 2.1× slower with 8 threads and 2.2× slower on CUDA. pybasin's arithmetic mode beats its own searchsorted mode only on 1 thread from about 20,000 rows (2.8 against 3.8 ms at N = 100,000).
4. **For pairwise grouping, pybasin is 1.5× slower on CPU at N = 100,000 and level on CUDA.** Attractors.jl takes 33–40 ns per row with two or three groups; pybasin's CPU kernel takes 50–60 ns per row and gains nothing from 8 threads, and the CUDA run (3.2 ms Hénon, 4.3 ms magnetic pendulum) is within 10% of Attractors.jl (5% faster for the Hénon map, 9% slower for the magnetic pendulum). Below about 20,000 rows the CUDA time is flat at 1.3–1.8 ms.
5. **First calls.** Julia compiles `group_features` on its first call: 145–240 ms for the histogram and pairwise configurations. pybasin's first call takes about 1 ms on CPU; the first CUDA call in a fresh process takes about 120 ms (CUDA context and kernel loading).

In a full basin stability run, integration usually dominates: these grouping times matter for large N and for repeated grouping in a continuation sweep.

## Reproduce

```bash
packages/pybasin/scripts/run_grouper_benchmarks.sh             # CPU and CUDA
packages/pybasin/scripts/run_grouper_benchmarks.sh --skip-cuda
```

`packages/pybasin/benchmarks/grouping/README.md` lists the commands for a single case or thread count.
