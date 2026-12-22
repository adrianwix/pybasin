# Grouping benchmark

Times only the grouping step: pybasin's `HistogramClusterer.fit_predict` and
`PairwiseComparisonClusterer.fit_predict` against Attractors.jl's `group_features` with
`GroupViaHistogram` and `GroupViaPairwiseComparison`, on the same feature matrix. The
histogram is timed with both lookups: `boundary_mode="searchsorted"` against
`precise = true` and `boundary_mode="arithmetic"` against `precise = false`. Method and
results: `packages/pybasin/docs/evaluation/performance/grouping.md`.

| File | Role |
| --- | --- |
| `settings.py` | Cases, sizes, thread counts and timing budget; bin edges and thresholds come from the case studies' `setup_*` modules. Writes `features/settings.json` for Julia. |
| `generate_features.jl` | One feature matrix per case (Attractors.jl pipeline) and the reference labels of both groupers at every size, in `features/` (not committed). |
| `benchmark_julia.jl` | Checks the labels, then times `group_features` with BenchmarkTools. |
| `benchmark_pybasin.py` | Checks every label against the reference, exits with status 1 on any difference, then times `fit_predict`. |
| `compare.py` | Checks that the results are complete and consistent, prints the table, plots. |
| `results/` | One JSON per implementation, device, thread count and case, with the summary statistics of every point (min, quartiles, median, max, mean, sample count, first call) and the machine, version and git provenance. |
| `raw_samples/` | The individual sample times of each results file, under the same name (not committed). |

## Run everything

```bash
packages/pybasin/scripts/run_grouper_benchmarks.sh            # CPU and CUDA
packages/pybasin/scripts/run_grouper_benchmarks.sh --skip-cuda
```

## Run one case or one thread count

```bash
JP=packages/pybasin/tests/accuracy/_julia_project
G=packages/pybasin/benchmarks/grouping
M=packages.pybasin.benchmarks.grouping

uv run python -m $M.settings
julia --threads=8 --project=$JP $G/generate_features.jl
OMP_NUM_THREADS=1 julia --threads=1 --project=$JP $G/benchmark_julia.jl magnetic_pendulum
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' uv run python -m $M.benchmark_pybasin \
    --device cpu --threads 1 --case magnetic_pendulum
uv run python -m $M.benchmark_pybasin --device cuda --threads 8 --case magnetic_pendulum
```

`--validate-only` runs only the label check. `compare.py` plots only when every
implementation, thread count and case is present (`--skip-cuda` leaves out CUDA).
