#!/usr/bin/env bash
# Regenerate the Attractors.jl references under packages/pybasin/tests/accuracy with the
# pinned Julia project.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v julia >/dev/null || { echo "julia not found on PATH" >&2; exit 1; }

JULIA_PROJECT="packages/pybasin/tests/accuracy/_julia_project"

echo "==> Hénon map (histogram + pairwise)..."
julia --project="$JULIA_PROJECT" \
    packages/pybasin/tests/accuracy/henon_map/generate_ground_truth.jl

echo ""
echo "==> Magnetic pendulum (histogram + pairwise)..."
julia --project="$JULIA_PROJECT" \
    packages/pybasin/tests/accuracy/magnetic_pendulum/generate_ground_truth.jl

echo ""
echo "==> Pairwise algorithmic fixtures..."
julia --project="$JULIA_PROJECT" \
    packages/pybasin/tests/accuracy/pairwise/generate_algorithmic_fixtures.jl

echo ""
echo "Ground truths written to packages/pybasin/tests/accuracy/{henon_map,magnetic_pendulum}/ground_truths/"
echo "Pairwise fixtures written to packages/pybasin/tests/accuracy/pairwise/fixtures/"
