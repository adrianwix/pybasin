#!/usr/bin/env bash
# Grouping benchmark: pybasin's HistogramClusterer (both boundary modes) and
# PairwiseComparisonClusterer against Attractors.jl's group_features, timed on shared
# feature matrices (code in
# packages/pybasin/benchmarks/grouping/, method and results on the "Grouping" page of the
# performance docs).
#
# Steps: write the settings, generate the feature matrices and reference labels (Julia),
# check that pybasin reproduces every reference label, time Attractors.jl and pybasin at
# each pinned thread count, time pybasin on CUDA, then check and plot the results. Any
# failed step stops the script; a failed label check stops it before any timing.
#
# Usage: packages/pybasin/scripts/run_grouper_benchmarks.sh [--skip-cuda]
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SKIP_CUDA=0
if [[ "${1:-}" == "--skip-cuda" ]]; then
    SKIP_CUDA=1
elif [[ $# -gt 0 ]]; then
    echo "usage: $0 [--skip-cuda]" >&2
    exit 2
fi

for tool in julia uv; do
    command -v "$tool" >/dev/null || { echo "error: $tool is not on PATH" >&2; exit 1; }
done

JULIA_PROJECT="packages/pybasin/tests/accuracy/_julia_project"
GROUPING="packages/pybasin/benchmarks/grouping"
PY_MODULE="packages.pybasin.benchmarks.grouping"

setting() {
    uv run python -m "$PY_MODULE.settings" --get "$1"
}

pinned() {
    local threads=$1
    shift
    OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads "$@"
}

echo "==> Settings"
uv run python -m "$PY_MODULE.settings"
read -r -a CPU_THREAD_COUNTS <<< "$(setting cpu_thread_counts)"
CUDA_THREAD_COUNT="$(setting cuda_thread_count)"
FEATURE_THREADS="$(nproc)"

echo "==> Feature matrices and reference labels (Attractors.jl, $FEATURE_THREADS threads)"
julia --threads="$FEATURE_THREADS" --project="$JULIA_PROJECT" "$GROUPING/generate_features.jl"

echo "==> Label check (pybasin CPU)"
CUDA_VISIBLE_DEVICES='' uv run python -m "$PY_MODULE.benchmark_pybasin" \
    --device cpu --threads "${CPU_THREAD_COUNTS[-1]}" --validate-only

for threads in "${CPU_THREAD_COUNTS[@]}"; do
    echo "==> Attractors.jl, $threads thread(s)"
    pinned "$threads" julia --threads="$threads" --project="$JULIA_PROJECT" \
        "$GROUPING/benchmark_julia.jl"
    echo "==> pybasin CPU, $threads thread(s)"
    CUDA_VISIBLE_DEVICES='' pinned "$threads" uv run python -m "$PY_MODULE.benchmark_pybasin" \
        --device cpu --threads "$threads"
done

if [[ $SKIP_CUDA -eq 0 ]]; then
    echo "==> pybasin CUDA, $CUDA_THREAD_COUNT CPU thread(s)"
    pinned "$CUDA_THREAD_COUNT" uv run python -m "$PY_MODULE.benchmark_pybasin" \
        --device cuda --threads "$CUDA_THREAD_COUNT"
    uv run python -m "$PY_MODULE.compare"
else
    uv run python -m "$PY_MODULE.compare" --skip-cuda
fi
