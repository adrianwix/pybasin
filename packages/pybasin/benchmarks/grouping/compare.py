# pyright: basic
"""Checks the grouping benchmark results for completeness and consistency, prints the
comparison table and plots it.

Every expected results file must exist, come from the same commit (with no local
changes), the same host and the same settings, describe the same feature matrix per
case, cover every grouper and size with labels that matched the Attractors.jl reference,
and record the thread count its file name states. Any problem exits with status 1 and
leaves the plots untouched.

Run with:
    uv run python -m packages.pybasin.benchmarks.grouping.compare [--skip-cuda]
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from benchmarks.utils import dual_export_figure
from packages.pybasin.benchmarks.grouping.common import REPO_ROOT, result_path
from packages.pybasin.benchmarks.grouping.settings import (
    CASES,
    CPU_THREAD_COUNTS,
    CUDA_THREAD_COUNT,
    GROUPERS,
    SIZES,
    TIMING,
)

DOCS_ASSETS_DIR = REPO_ROOT / "packages" / "pybasin" / "docs" / "assets" / "benchmarks" / "grouping"
THESIS_DIR = REPO_ROOT / "artifacts" / "benchmarks" / "grouping"

GROUPER_TITLES = {
    "histogram_searchsorted": (
        'HistogramClusterer (boundary_mode="searchsorted") vs GroupViaHistogram (precise = true)'
    ),
    "histogram_arithmetic": (
        'HistogramClusterer (boundary_mode="arithmetic") vs GroupViaHistogram (precise = false)'
    ),
    "pairwise": "PairwiseComparisonClusterer vs GroupViaPairwiseComparison",
}
CASE_TITLES = {"henon_map": "Hénon map", "magnetic_pendulum": "Magnetic pendulum"}
COLORS = {"Attractors.jl": "#f47230", "pybasin CPU": "#257de0", "pybasin CUDA": "#00b894"}
LINESTYLES = {1: "-", 8: "--"}


def expected_runs(skip_cuda: bool) -> list[tuple[str, str, int]]:
    """``(implementation, device, threads)`` of every run the comparison needs.

    :param skip_cuda: Leave out the pybasin CUDA run.
    :return: The runs, in plotting order.
    """
    runs = [("julia", "cpu", t) for t in CPU_THREAD_COUNTS]
    runs += [("pybasin", "cpu", t) for t in CPU_THREAD_COUNTS]
    if not skip_cuda:
        runs.append(("pybasin", "cuda", CUDA_THREAD_COUNT))
    return runs


def recorded_threads(result: dict[str, Any]) -> int:
    machine = result["machine"]
    return (
        machine["julia_threads"]
        if result["implementation"] == "Attractors.jl"
        else machine["torch_threads"]
    )


def check_results(results: dict[Path, dict[str, Any] | None]) -> list[str]:
    """Every problem that makes the set of results unfit for one comparison.

    :param results: Parsed results per expected path, ``None`` for a missing file.
    :return: One message per problem; empty when the results are complete and consistent.
    """
    problems: list[str] = []
    present = {path: r for path, r in results.items() if r is not None}
    problems += [f"missing: {path}" for path, r in results.items() if r is None]

    for field, describe in (
        (lambda r: r["git"]["sha"], "commit"),
        (lambda r: r["machine"]["hostname"], "host"),
    ):
        values = {field(r) for r in present.values()}
        if len(values) > 1:
            problems.append(f"results come from more than one {describe}: {sorted(values)}")

    expected_points = {(g, n) for g in GROUPERS for n in SIZES}
    for case in CASES:
        shas = {r["features_sha256"] for r in present.values() if r["case"] == case}
        if len(shas) > 1:
            problems.append(f"{case}: results timed different feature matrices")

    for path, r in present.items():
        name = path.name
        if r["git"]["dirty"]:
            problems.append(f"{name}: produced with local changes")
        if r["case_settings"] != CASES[r["case"]]:
            problems.append(f"{name}: case settings differ from settings.py")
        if r["timing"] != TIMING:
            problems.append(f"{name}: timing budget differs from settings.py")
        if recorded_threads(r) != r["threads"] or f"_t{r['threads']}_" not in name:
            problems.append(f"{name}: recorded thread count does not match the run")
        points = {(p["grouper"], p["n"]): p for p in r["points"]}
        if set(points) != expected_points:
            problems.append(f"{name}: points {sorted(expected_points - set(points))} missing")
        min_samples = 1 if r["implementation"] == "Attractors.jl" else int(TIMING["min_samples"])
        for (grouper, n), p in sorted(points.items()):
            if not p["labels_match_reference"]:
                problems.append(f"{name}: {grouper} n = {n} labels differ from the reference")
            if p["summary_s"]["n_samples"] < min_samples:
                problems.append(f"{name}: {grouper} n = {n} has too few samples")
    return problems


def series_label(result: dict[str, Any]) -> str:
    if result["implementation"] == "Attractors.jl":
        return "Attractors.jl"
    return f"pybasin {result['device'].upper()}"


def to_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        for p in r["points"]:
            s = p["summary_s"]
            rows.append({
                "case": r["case"],
                "grouper": p["grouper"],
                "n": p["n"],
                "implementation": series_label(r),
                "threads": r["threads"],
                "min_ms": s["min"] * 1e3,
                "q25_ms": s["q25"] * 1e3,
                "median_ms": s["median"] * 1e3,
                "q75_ms": s["q75"] * 1e3,
                "max_ms": s["max"] * 1e3,
                "samples": s["n_samples"],
                "first_call_ms": p["first_call_s"] * 1e3,
            })
    return pd.DataFrame(rows)


def build_figure(df: pd.DataFrame, grouper: str) -> Figure:
    cases = list(CASES)
    fig, axes = plt.subplots(1, len(cases), figsize=(12, 5), sharey=True)
    for ax, case in zip(axes, cases, strict=True):
        sub = df.loc[(df["case"] == case) & (df["grouper"] == grouper)]
        keys = sub[["implementation", "threads"]].drop_duplicates().itertuples(index=False)
        for impl, threads in keys:
            mask = (sub["implementation"] == impl) & (sub["threads"] == threads)
            series = sub.loc[mask].sort_values(by="n")
            ax.errorbar(
                series["n"],
                series["median_ms"],
                yerr=[
                    series["median_ms"] - series["q25_ms"],
                    series["q75_ms"] - series["median_ms"],
                ],
                color=COLORS[str(impl)],
                linestyle=LINESTYLES.get(int(threads), ":"),
                linewidth=2,
                marker="o",
                markersize=5,
                capsize=3,
                label=f"{impl}, {threads} thread{'s' if threads != 1 else ''}",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(CASE_TITLES.get(case, case))
        ax.set_xlabel("Feature rows (N)")
        ax.grid(True, alpha=0.3, which="both")
    axes[0].set_ylabel("Median time per call (ms), bars: interquartile range")
    axes[-1].legend(fontsize=8)
    fig.suptitle(GROUPER_TITLES[grouper])
    fig.tight_layout()
    return fig


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare the grouping benchmark results.")
    parser.add_argument("--skip-cuda", action="store_true", help="compare without the CUDA run")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    paths = [
        result_path(impl, device, threads, case)
        for impl, device, threads in expected_runs(args.skip_cuda)
        for case in CASES
    ]
    results = {p: json.loads(p.read_text()) if p.exists() else None for p in paths}
    problems = check_results(results)
    if problems:
        print(
            "Results are incomplete or inconsistent; no plots written:\n  " + "\n  ".join(problems)
        )
        return 1

    present = [r for r in results.values() if r is not None]
    df = to_frame(present)
    pd.set_option("display.width", 200)
    for grouper in GROUPERS:
        print(f"\n=== {GROUPER_TITLES[grouper]} ===")
        print(
            df
            .loc[df["grouper"] == grouper]
            .sort_values(by=["case", "n", "implementation", "threads"])
            .drop(columns="grouper")
            .to_string(index=False, float_format=lambda v: f"{v:.4g}")
        )

    for grouper in GROUPERS:
        name = f"{grouper}_grouping"
        dual_export_figure(
            partial(build_figure, df, grouper),
            docs_name=f"{name}.png",
            docs_dir=DOCS_ASSETS_DIR,
            thesis_name=f"{name}.pdf",
            thesis_dir=THESIS_DIR,
        )
        print(f"Wrote {DOCS_ASSETS_DIR / f'{name}.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
