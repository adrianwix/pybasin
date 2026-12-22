"""Times pybasin's `HistogramClusterer.fit_predict` and `PairwiseComparisonClusterer.fit_predict`
on the shared feature matrices of `generate_features.jl`.

The run has two phases:

1. **Validation.** For every case, grouper and size, the first call on the first ``n``
   rows (on the target device, in ``float64``) is timed on its own. Its labels must equal
   the Attractors.jl reference labels. A single difference exits with status 1 before any
   timing starts and before any results file is written.
2. **Timing.** For every point: ``gc.collect()``, one discarded warm-up call, then one
   call per sample until `settings.TIMING` is used up, as `benchmark_julia.jl` does with
   BenchmarkTools. On CUDA every sample synchronizes the device before reading the clock.

The feature matrix is on the device before the clock starts; the estimator is built once
per point, like the configuration object on the Julia side. Writes
``results/pybasin_<device>_t<threads>_<case>.json`` per case with the summary statistics
of every point, and the individual sample times to the same file name in
``raw_samples/``, which is not committed.

Run with:
    uv run python -m packages.pybasin.benchmarks.grouping.benchmark_pybasin \
        --device cpu --threads 1 [--case henon_map] [--validate-only]
"""

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from packages.pybasin.benchmarks.grouping.common import (
    label_mismatches,
    load_features,
    load_reference_labels,
    provenance,
    raw_samples_path,
    result_path,
    summarize,
)
from packages.pybasin.benchmarks.grouping.settings import CASES, GROUPERS, SIZES, TIMING
from pybasin.predictors.histogram_clusterer import HistogramClusterer
from pybasin.predictors.pairwise_comparison_clusterer import PairwiseComparisonClusterer


def make_grouper(grouper: str, case: str) -> HistogramClusterer | PairwiseComparisonClusterer:
    """The case study's grouper configuration.

    :param grouper: A name in `settings.GROUPERS`.
    :param case: Case name, a key of `settings.CASES`.
    :return: A new estimator.
    """
    case_settings = CASES[case]
    if grouper == "histogram_searchsorted":
        return HistogramClusterer(
            bin_edges=case_settings["histogram_bin_edges"], boundary_mode="searchsorted"
        )
    if grouper == "histogram_arithmetic":
        return HistogramClusterer(
            bin_edges=case_settings["histogram_bin_edges"], boundary_mode="arithmetic"
        )
    if grouper == "pairwise":
        return PairwiseComparisonClusterer(
            threshold=case_settings["pairwise_threshold"], rescale_features=False
        )
    raise ValueError(f"unknown grouper {grouper!r}")


def make_call(
    estimator: HistogramClusterer | PairwiseComparisonClusterer, x: torch.Tensor
) -> Callable[[], torch.Tensor]:
    """One timed unit: ``fit_predict`` on ``x``, then a device synchronization on CUDA.

    :param estimator: The grouper.
    :param x: Feature matrix, already on its device.
    :return: Zero-argument callable returning the labels.
    """
    synchronize = x.is_cuda

    def call() -> torch.Tensor:
        labels = estimator.fit_predict(x)
        if synchronize:
            torch.cuda.synchronize(x.device)
        return labels

    return call


def sample_times(
    call: Callable[[], Any],
    *,
    seconds: float,
    max_samples: int,
    min_samples: int,
    clock: Callable[[], float] = time.perf_counter,
) -> list[float]:
    """Sample times of ``call``: ``gc.collect()``, one discarded warm-up call, then one
    call per sample until ``seconds`` have passed and at least ``min_samples`` are taken,
    or ``max_samples`` are taken.

    :param call: The timed unit.
    :param seconds: Time budget of the sampling loop.
    :param max_samples: Upper bound on the sample count.
    :param min_samples: Lower bound on the sample count.
    :param clock: Clock in seconds.
    :return: Sample times in seconds.
    """
    gc.collect()
    call()
    times: list[float] = []
    start = clock()
    while len(times) < max_samples:
        t0 = clock()
        call()
        times.append(clock() - t0)
        if len(times) >= min_samples and clock() - start >= seconds:
            break
    return times


def validate_case(
    case: str, features: np.ndarray, device: str
) -> tuple[dict[tuple[str, int], float], list[str]]:
    """First call of every point and its comparison with the reference labels.

    :param case: Case name.
    :param features: The case's feature matrix.
    :param device: Torch device.
    :return: ``(first_call_s, failures)``: first-call time per ``(grouper, n)`` and one
        message per point whose labels differ from the reference.
    """
    reference = load_reference_labels(case)
    first_call: dict[tuple[str, int], float] = {}
    failures: list[str] = []
    for grouper in GROUPERS:
        for n in SIZES:
            x = torch.as_tensor(features[:n], device=device)
            call = make_call(make_grouper(grouper, case), x)
            t0 = time.perf_counter()
            labels = call().cpu().numpy()
            first_call[(grouper, n)] = time.perf_counter() - t0
            mismatches = label_mismatches(labels, reference[grouper][n])
            status = "labels match" if mismatches == 0 else f"{mismatches} labels differ"
            print(
                f"{case} {grouper} n = {n}: first call {first_call[(grouper, n)] * 1e3:.3f} ms, "
                f"{status}",
                flush=True,
            )
            if mismatches:
                failures.append(f"{case} {grouper} n = {n}: {mismatches} labels differ")
    return first_call, failures


def time_case(
    case: str, features: np.ndarray, device: str, first_call: dict[tuple[str, int], float]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Time every point of ``case``.

    :return: ``(points, raw_samples)``: the summary of every point, and its sample times.
    """
    points: list[dict[str, Any]] = []
    raw_samples: list[dict[str, Any]] = []
    for grouper in GROUPERS:
        for n in SIZES:
            x = torch.as_tensor(features[:n], device=device)
            call = make_call(make_grouper(grouper, case), x)
            times = sample_times(
                call,
                seconds=float(TIMING["seconds"]),
                max_samples=int(TIMING["max_samples"]),
                min_samples=int(TIMING["min_samples"]),
            )
            summary = summarize(times)
            print(
                f"{case} {grouper} n = {n}: median {summary['median'] * 1e3:.4f} ms, "
                f"min {summary['min'] * 1e3:.4f} ms, {summary['n_samples']} samples",
                flush=True,
            )
            points.append({
                "grouper": grouper,
                "n": n,
                "first_call_s": first_call[(grouper, n)],
                "summary_s": summary,
                "labels_match_reference": True,
            })
            raw_samples.append({"grouper": grouper, "n": n, "times_s": times})
    return points, raw_samples


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--case", action="append", choices=sorted(CASES), dest="cases")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    if torch.get_num_threads() != args.threads:
        print(f"torch runs {torch.get_num_threads()} threads, not {args.threads}")
        return 1
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available")
        return 1
    cases: list[str] = args.cases or sorted(CASES)

    loaded = {case: load_features(case) for case in cases}
    validated: dict[str, dict[tuple[str, int], float]] = {}
    failures: list[str] = []
    for case in cases:
        validated[case], case_failures = validate_case(case, loaded[case][0], args.device)
        failures += case_failures
    if failures:
        print("VALIDATION FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("Validation passed: every point matches the Attractors.jl labels.")
    if args.validate_only:
        return 0

    for case in cases:
        features, sha = loaded[case]
        points, raw_samples = time_case(case, features, args.device, validated[case])
        result = {
            **provenance(args.device),
            "implementation": "pybasin",
            "device": args.device,
            "threads": args.threads,
            "case": case,
            "case_settings": CASES[case],
            "timing": TIMING,
            "features_sha256": sha,
            "points": points,
        }
        out = result_path("pybasin", args.device, args.threads, case)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n")
        raw = raw_samples_path("pybasin", args.device, args.threads, case)
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps({"git": result["git"], "points": raw_samples}) + "\n")
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
