"""Validate pybasin against bSTAB's MATLAB results on bSTAB's own initial conditions.

For every study in ``bstab_cases.CASES`` this script downloads bSTAB's ``results.mat``
from the pinned fork commit, verifies its checksum, runs the matching pybasin case-study
setup on exactly bSTAB's initial conditions, and compares the two label vectors sample
by sample. Results go to ``results/bstab_validation.json``.

Usage (from the repository root)::

    uv run python validation/bstab/run_bstab_validation.py
    uv run python validation/bstab/run_bstab_validation.py --case duffing_supervised friction

Running a subset of cases updates only those entries in the results file. The exit
status is 1 when any compared point outside an informational case fails the agreement
criterion.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np
import scipy  # pyright: ignore[reportMissingTypeStubs]
import torch
from bstab_cases import CASES, CASES_BY_ID, ValidationCase
from bstab_reference import (
    ReferenceManifest,
    ReferencePoint,
    ReferenceStudy,
    fetch_reference_file,
    load_manifest,
    load_reference_study,
)
from scipy.optimize import linear_sum_assignment  # pyright: ignore[reportMissingTypeStubs]
from sklearn.metrics import adjusted_rand_score  # pyright: ignore[reportMissingTypeStubs]
from test_support import compute_basin_fraction_comparisons, compute_classification_metrics

from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.samplers import CsvSampler
from pybasin.solvers import JaxSolver

SUITE_DIR = Path(__file__).parent
REPO_ROOT = SUITE_DIR.parent.parent
DEFAULT_CACHE_DIR = SUITE_DIR / ".cache"
DEFAULT_OUTPUT = SUITE_DIR / "results" / "bstab_validation.json"

MCC_THRESHOLD = 0.98
"""Minimum Matthews correlation coefficient for a point to count as agreeing.

0.98 is the maintainer's acceptance level for comparisons against an external
reference, shared with the case-study accuracy tests. The two tools integrate with
different Runge-Kutta implementations, so initial conditions within integration error
of a basin boundary may land on different attractors; 0.98 leaves room for those few
boundary samples and fails any systematic misclassification of a basin.
"""

CRITERION = (
    f"A point agrees when the Matthews correlation coefficient of the paired labels is at "
    f"least {MCC_THRESHOLD}. The MCC is 1 when both tools label every sample alike, also "
    "where bSTAB finds a single attractor, and undefined when the labelings differ and one "
    "of them has a single class; an undefined MCC counts as disagreeing. A point where "
    "pybasin's integration fails counts as disagreeing. Informational cases are reported "
    "in full but do not count toward the result."
)


SOURCE_PATHS = ("packages/pybasin", "packages/case_studies")
"""Directories whose code produces the pybasin side of the comparison."""


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _source_commit() -> dict[str, Any]:
    """Identify the pybasin and case-study source a run used.

    The results file is committed together with the suite, so the run cannot name the
    commit that will contain it. It names the last commit that changed the code under
    test instead, and whether that code had uncommitted changes.
    """
    return {
        "pybasin_source_commit": _git("log", "-1", "--format=%H", "--", *SOURCE_PATHS),
        "pybasin_source_modified": bool(_git("status", "--porcelain", "--", *SOURCE_PATHS)),
    }


def _cpu_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _environment(device: str) -> dict[str, Any]:
    return {
        **_source_commit(),
        "date": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "device": device,
        "cpu": _cpu_name(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }


def _check_base_parameters(case: ValidationCase, study: ReferenceStudy) -> None:
    """Fail fast when the pybasin setup and bSTAB were run with different base parameters."""
    reference = np.atleast_1d(np.asarray(study.settings["ode_params"], dtype=np.float64))
    params = cast(dict[str, float], case.setup()["ode_system"].params)
    actual = np.array([float(params[name]) for name in case.ode_param_names])
    if reference.shape != actual.shape or not np.allclose(reference, actual):
        raise ValueError(
            f"{case.case_id}: bSTAB odeParams {reference.tolist()} differ from pybasin "
            f"{dict(zip(case.ode_param_names, actual.tolist(), strict=True))}"
        )


def _write_point_csv(point: ReferencePoint, path: Path) -> list[str]:
    columns = [f"x{i + 1}" for i in range(point.initial_conditions.shape[1])]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        point.initial_conditions,
        fmt="%.17g",
        delimiter=",",
        header=",".join(columns),
        comments="",
    )
    return columns


def _pybasin_settings(solver: JaxSolver) -> dict[str, Any]:
    return {
        "solver": f"JaxSolver({solver.method.__class__.__name__})",
        "time_span": list(solver.t_span),
        "saved_window": list(solver.t_eval) if solver.t_eval is not None else None,
        "saved_steps": solver.t_steps,
        "rtol": solver.rtol,
        "atol": solver.atol,
        "initial_condition_dtype": "float32",
    }


@dataclass(frozen=True)
class PybasinRun:
    """Outcome of one pybasin run on a reference point.

    :ivar settings: Integration settings the run used.
    :ivar labels: Label per initial condition, or ``None`` when integration failed.
    :ivar error: The integration error message when integration failed.
    """

    settings: dict[str, Any]
    labels: np.ndarray | None
    error: str | None


INTEGRATION_FAILURE_PREFIX = "JAX/Diffrax integration failed"
"""Start of the message ``JaxSolver`` raises when Diffrax cannot finish a batch."""


def _error_summary(error: Exception) -> str:
    """Return the line of a (possibly multi-line) JAX error that names the failure."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    named = [line for line in lines if "Error: " in line]
    return named[-1] if named else lines[0]


def _run_pybasin(
    case: ValidationCase, point: ReferencePoint, csv_path: Path, device: str
) -> PybasinRun:
    setup = case.setup()
    ode_system = setup["ode_system"]
    base_solver = setup.get("solver")
    if not isinstance(base_solver, JaxSolver):
        raise TypeError(f"{case.case_id}: expected a JaxSolver, got {type(base_solver)}")
    solver = base_solver.clone(device=device, cache_dir=None)

    if case.sweep is not None and point.parameter is not None:
        if case.sweep.kind == "ode_parameter":
            cast(dict[str, float], ode_system.params)[case.sweep.name] = point.parameter
        elif case.sweep.kind == "solver_rtol":
            solver.rtol = point.parameter

    columns = _write_point_csv(point, csv_path)
    sampler = CsvSampler(csv_path, coordinate_columns=columns, device=device)
    if case.unsupervised_predictor is not None:
        predictor = case.unsupervised_predictor()
        template_integrator = None
    else:
        predictor = setup.get("estimator")
        template_integrator = setup.get("template_integrator")

    bse = BasinStabilityEstimator(
        n=sampler.n_samples,
        ode_system=ode_system,
        sampler=sampler,
        solver=solver,
        feature_extractor=setup.get("feature_extractor"),
        predictor=predictor,  # pyright: ignore[reportArgumentType]
        template_integrator=template_integrator,
        feature_selector=None,
    )
    settings = _pybasin_settings(solver)
    try:
        result = bse.run()
    except RuntimeError as error:
        if not str(error).startswith(INTEGRATION_FAILURE_PREFIX):
            raise
        return PybasinRun(settings, None, _error_summary(error))
    labels = result["labels"]
    if labels is None:
        raise ValueError(f"{case.case_id}: pybasin returned no labels")
    return PybasinRun(settings, np.array([str(label) for label in labels]), None)


def _match_clusters(reference: np.ndarray, predicted: np.ndarray) -> dict[str, str]:
    """Map each pybasin cluster id to the bSTAB label it agrees with most, one-to-one.

    Clusters left without a partner keep their id, prefixed so they cannot collide with
    a bSTAB label.
    """
    reference_labels = sorted(set(reference.tolist()))
    predicted_labels = sorted(set(predicted.tolist()))
    overlap = np.array([
        [np.count_nonzero((predicted == p) & (reference == r)) for r in reference_labels]
        for p in predicted_labels
    ])
    rows, cols = cast(tuple[np.ndarray, np.ndarray], linear_sum_assignment(-overlap))
    mapping = {p: f"unmatched cluster {p}" for p in predicted_labels}
    for row, col in zip(rows.tolist(), cols.tolist(), strict=True):
        mapping[predicted_labels[row]] = reference_labels[col]
    return mapping


def _compare(reference: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    """Paired comparison of bSTAB's and pybasin's labels for the same initial conditions."""
    metrics = compute_classification_metrics(reference, predicted)
    fractions = [
        {
            "label": comparison.label,
            "bstab": comparison.reference_bs,
            "bstab_se": comparison.reference_e_abs,
            "pybasin": comparison.actual_bs,
            "pybasin_se": comparison.actual_e_abs,
            "difference": comparison.actual_bs - comparison.reference_bs,
            "paired_z": comparison.sampling_uncertainty_z_score,
        }
        for comparison in compute_basin_fraction_comparisons(reference, predicted)
    ]

    mcc = metrics.matthews_corrcoef
    mcc_defined = not math.isnan(mcc)
    return {
        "n_samples": metrics.sample_count,
        "matthews_corrcoef": mcc if mcc_defined else None,
        "macro_f1": metrics.macro_f1,
        "mismatch_count": metrics.mismatch_count,
        "mismatch_rate": metrics.mismatch_rate,
        "single_attractor": len(set(reference.tolist())) == 1,
        "passed": mcc_defined and mcc >= MCC_THRESHOLD,
        "fractions": fractions,
    }


def _run_case(
    case: ValidationCase, manifest: ReferenceManifest, cache_dir: Path, device: str
) -> dict[str, Any]:
    mat_path = fetch_reference_file(manifest, case.reference_path, cache_dir)
    study = load_reference_study(mat_path, case.reference_path)
    _check_base_parameters(case, study)

    started = time.perf_counter()
    points: list[dict[str, Any]] = []
    pybasin_settings: dict[str, Any] = {}
    for index, point in enumerate(study.points):
        csv_path = cache_dir / "initial_conditions" / case.case_id / f"point_{index:03d}.csv"
        run = _run_pybasin(case, point, csv_path, device)
        pybasin_settings = run.settings
        reference = point.labels
        entry: dict[str, Any] = {"parameter": point.parameter}
        if run.labels is None:
            entry.update({"n_samples": len(reference), "error": run.error, "passed": False})
            points.append(entry)
            print(
                f"  [{index + 1}/{len(study.points)}] parameter={point.parameter} "
                f"n={len(reference)} pybasin failed: {run.error}",
                flush=True,
            )
            continue
        predicted = run.labels
        if case.label_map is None:
            mapping = _match_clusters(reference, predicted)
            entry["adjusted_rand_index"] = float(adjusted_rand_score(reference, predicted))
            entry["cluster_matching"] = mapping
            predicted = np.array([mapping[label] for label in predicted])
        else:
            to_bstab = {value: key for key, value in case.label_map.items()}
            predicted = np.array([to_bstab.get(label, label) for label in predicted])
        entry.update(_compare(reference, predicted))
        points.append(entry)
        mcc = entry["matthews_corrcoef"]
        mcc_text = "MCC n/a" if mcc is None else f"MCC {mcc:.4f}"
        print(
            f"  [{index + 1}/{len(study.points)}] parameter={point.parameter} "
            f"n={entry['n_samples']} {mcc_text} mismatches={entry['mismatch_count']} "
            f"{'ok' if entry['passed'] else 'DISAGREES'}",
            flush=True,
        )

    return {
        "title": case.title,
        "reference_path": case.reference_path,
        "sweep": None if case.sweep is None else {"kind": case.sweep.kind, "name": case.sweep.name},
        "bstab_settings": study.settings,
        "pybasin_settings": pybasin_settings,
        "points": points,
        "passed": all(point["passed"] for point in points),
        "informational": case.informational,
        "runtime_seconds": time.perf_counter() - started,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate pybasin against bSTAB's MATLAB results.")
    parser.add_argument(
        "--case",
        nargs="+",
        choices=sorted(CASES_BY_ID),
        help="Run only these cases (default: all).",
    )
    parser.add_argument("--device", default="cpu", help="Device for integration (cpu, cuda).")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    selected = [CASES_BY_ID[case_id] for case_id in args.case] if args.case else list(CASES)
    manifest = load_manifest()
    output = cast(Path, args.output)
    results: dict[str, Any] = json.loads(output.read_text()) if output.exists() else {}
    results["reference"] = {
        "repository": manifest.repository,
        "branch": manifest.branch,
        "commit": manifest.commit,
    }
    results["criterion"] = CRITERION
    results.setdefault("cases", {})

    for case in selected:
        print(f"{case.case_id}: {case.reference_path}", flush=True)
        results["cases"][case.case_id] = {
            **_run_case(case, manifest, cast(Path, args.cache_dir), cast(str, args.device)),
            "environment": _environment(cast(str, args.device)),
        }
        results["cases"] = {
            case_id: results["cases"][case_id]
            for case_id in CASES_BY_ID
            if case_id in results["cases"]
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2) + "\n")

    failed = [
        case.case_id
        for case in selected
        if case.informational is None and not results["cases"][case.case_id]["passed"]
    ]
    informational = [
        case.case_id
        for case in selected
        if case.informational is not None and not results["cases"][case.case_id]["passed"]
    ]
    if informational:
        print(f"Informational cases with disagreeing points: {', '.join(informational)}")
    print(f"Wrote {output}")
    if failed:
        print(f"Cases with disagreeing points: {', '.join(failed)}")
        return 1
    print("All selected cases agree with bSTAB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
