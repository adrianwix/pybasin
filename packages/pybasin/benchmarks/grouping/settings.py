"""Workload of the grouping benchmark, defined once for the Python and the Julia scripts.

Bin edges and pairwise thresholds come from the case studies' setup modules.
`write_settings` writes everything here to ``features/settings.json``, which
`generate_features.jl` and `benchmark_julia.jl` read.

Run with:
    uv run python -m packages.pybasin.benchmarks.grouping.settings [--get KEY]

``--get KEY`` prints one top-level entry of `settings_dict` instead (a list as
space-separated values), for the run script.
"""

import argparse
import json
from pathlib import Path
from typing import Any, cast

from case_studies.henon_map.setup_henon_map_system import (
    HISTOGRAM_BIN_EDGES as HENON_BIN_EDGES,
)
from case_studies.henon_map.setup_henon_map_system import (
    PAIRWISE_THRESHOLD as HENON_PAIRWISE_THRESHOLD,
)
from case_studies.magnetic_pendulum.setup_magnetic_pendulum_system import (
    HISTOGRAM_BIN_EDGES_X as MAGNETIC_BIN_EDGES_X,
)
from case_studies.magnetic_pendulum.setup_magnetic_pendulum_system import (
    HISTOGRAM_BIN_EDGES_Y as MAGNETIC_BIN_EDGES_Y,
)
from case_studies.magnetic_pendulum.setup_magnetic_pendulum_system import (
    PAIRWISE_THRESHOLD as MAGNETIC_PAIRWISE_THRESHOLD,
)

GROUPING_DIR = Path(__file__).resolve().parent
FEATURES_DIR = GROUPING_DIR / "features"
RESULTS_DIR = GROUPING_DIR / "results"
RAW_SAMPLES_DIR = GROUPING_DIR / "raw_samples"
SETTINGS_PATH = FEATURES_DIR / "settings.json"

CASES: dict[str, dict[str, Any]] = {
    "henon_map": {
        "seed": 12444,
        "histogram_bin_edges": [HENON_BIN_EDGES, HENON_BIN_EDGES],
        "pairwise_threshold": HENON_PAIRWISE_THRESHOLD,
    },
    "magnetic_pendulum": {
        "seed": 1234,
        "histogram_bin_edges": [MAGNETIC_BIN_EDGES_X, MAGNETIC_BIN_EDGES_Y],
        "pairwise_threshold": MAGNETIC_PAIRWISE_THRESHOLD,
    },
}
"""Per case: the seed of the initial-condition sampler, and the grouper settings of the
case study. Both groupers run with ``rescale_features=False``, as in the case studies."""

GROUPERS: tuple[str, ...] = ("histogram_searchsorted", "histogram_arithmetic", "pairwise")
"""Grouper configurations, each timed against its Attractors.jl counterpart:

- ``histogram_searchsorted``: `HistogramClusterer` with ``boundary_mode="searchsorted"``
  against `GroupViaHistogram` with ``FixedRectangularBinning(ranges, true)``
  (``precise = true``, a ``searchsortedlast`` lookup);
- ``histogram_arithmetic``: ``boundary_mode="arithmetic"`` against
  ``FixedRectangularBinning(ranges, false)`` (``precise = false``, Attractors.jl's
  default: ``floor((x - lo) / step)``);
- ``pairwise``: `PairwiseComparisonClusterer` against `GroupViaPairwiseComparison`."""

SIZES: list[int] = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000]
"""Feature-matrix sizes. Size ``n`` uses the first ``n`` rows of one matrix of
``max(SIZES)`` rows per case."""

CPU_THREAD_COUNTS: list[int] = [1, 8]
"""Thread counts of the matched CPU runs. Each count is pinned in both languages."""

CUDA_THREAD_COUNT = 8
"""CPU thread count of the pybasin CUDA run."""

TIMING: dict[str, float | int] = {
    "seconds": 2.0,
    "max_samples": 1000,
    "min_samples": 5,
}
"""Per-point sampling budget: one call per sample, samples are collected until
``seconds`` have passed or ``max_samples`` are taken. BenchmarkTools takes at least one
sample; the Python loop takes at least ``min_samples``, because the slowest Python points
would otherwise get a single sample."""


def settings_dict() -> dict[str, Any]:
    """The workload as one JSON-serializable mapping.

    :return: Cases, groupers, sizes, thread counts and timing budget.
    """
    return {
        "cases": CASES,
        "groupers": list(GROUPERS),
        "sizes": SIZES,
        "cpu_thread_counts": CPU_THREAD_COUNTS,
        "cuda_thread_count": CUDA_THREAD_COUNT,
        "timing": TIMING,
    }


def write_settings(path: Path = SETTINGS_PATH) -> None:
    """Write `settings_dict` to ``path`` for the Julia scripts.

    :param path: Output JSON path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings_dict(), indent=2) + "\n")
    print(f"Wrote {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write or query the grouping benchmark settings.")
    parser.add_argument("--get", metavar="KEY", choices=sorted(settings_dict()))
    args = parser.parse_args(argv)
    if args.get is None:
        write_settings()
        return
    value: object = settings_dict()[args.get]
    if isinstance(value, list):
        print(" ".join(str(v) for v in cast(list[object], value)))
    else:
        print(value)


if __name__ == "__main__":
    main()
