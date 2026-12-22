"""Helpers shared by `benchmark_pybasin.py` and `compare.py`: feature and label I/O,
result-file names, summary statistics and provenance."""

import hashlib
import json
import platform
import socket
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from test_support.julia_labels import julia_labels_to_pybasin

from packages.pybasin.benchmarks.grouping.settings import (
    FEATURES_DIR,
    RAW_SAMPLES_DIR,
    RESULTS_DIR,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


def features_path(case: str) -> Path:
    return FEATURES_DIR / f"{case}_features.csv"


def reference_labels_path(case: str) -> Path:
    return FEATURES_DIR / f"{case}_reference_labels.json"


def provenance_path(case: str) -> Path:
    return FEATURES_DIR / f"{case}_provenance.json"


def result_path(implementation: str, device: str, threads: int, case: str) -> Path:
    """Results file of one run: ``<implementation>_<device>_t<threads>_<case>.json``.

    :param implementation: ``"julia"`` or ``"pybasin"``.
    :param device: ``"cpu"`` or ``"cuda"``.
    :param threads: Pinned CPU thread count of the run.
    :param case: Case name, a key of `settings.CASES`.
    :return: Path inside `settings.RESULTS_DIR`.
    """
    return RESULTS_DIR / f"{implementation}_{device}_t{threads}_{case}.json"


def raw_samples_path(implementation: str, device: str, threads: int, case: str) -> Path:
    """Sample times of one run, under the name of its `result_path` in
    `settings.RAW_SAMPLES_DIR` (not committed).
    """
    return RAW_SAMPLES_DIR / result_path(implementation, device, threads, case).name


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_features(case: str) -> tuple[np.ndarray, str]:
    """The case's feature matrix and the SHA-256 of its CSV, checked against the provenance
    written by `generate_features.jl`.

    :param case: Case name.
    :return: ``(features, sha256)``, features of shape ``(n_max, 2)`` in ``float64``.
    :raises ValueError: If the CSV differs from the file the provenance describes.
    """
    path = features_path(case)
    sha = file_sha256(path)
    recorded = json.loads(provenance_path(case).read_text())["features_sha256"]
    if sha != recorded:
        raise ValueError(f"{path} does not match its provenance; regenerate the features")
    features = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    return features, sha


def load_reference_labels(case: str) -> dict[str, dict[int, np.ndarray]]:
    """Attractors.jl labels per grouper and size, in pybasin's zero-based numbering.

    :param case: Case name.
    :return: ``{grouper: {n: labels}}``.
    """
    raw = json.loads(reference_labels_path(case).read_text())
    return {
        grouper: {
            int(n): julia_labels_to_pybasin(np.asarray(labels, dtype=np.int64))
            for n, labels in by_size.items()
        }
        for grouper, by_size in raw.items()
    }


def label_mismatches(labels: np.ndarray, reference: np.ndarray) -> int:
    """Number of rows whose label differs from the reference (all rows on a length mismatch).

    :param labels: Labels to check, shape ``(n,)``.
    :param reference: Reference labels, shape ``(n,)``.
    :return: Count of differing rows.
    """
    if labels.shape != reference.shape:
        return max(labels.size, reference.size)
    return int(np.count_nonzero(labels != reference))


def summarize(times_s: list[float]) -> dict[str, float | int]:
    """Summary statistics of one point's sample times, the same set `benchmark_julia.jl`
    records (quantiles with linear interpolation, as `Statistics.quantile`).

    :param times_s: Sample times in seconds.
    :return: min, q25, median, q75, max, mean and the sample count.
    """
    t = np.asarray(times_s, dtype=np.float64)
    return {
        "min": float(t.min()),
        "q25": float(np.quantile(t, 0.25)),
        "median": float(np.median(t)),
        "q75": float(np.quantile(t, 0.75)),
        "max": float(t.max()),
        "mean": float(t.mean()),
        "n_samples": int(t.size),
    }


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def git_info() -> dict[str, Any]:
    """Commit, tree of ``packages/pybasin/src`` and whether tracked files outside the
    results folder differ from the commit."""
    dirty = (
        subprocess.run(
            [
                "git",
                "diff",
                "--quiet",
                "HEAD",
                "--",
                ".",
                ":!packages/pybasin/benchmarks/grouping/results",
            ],
            cwd=REPO_ROOT,
        ).returncode
        != 0
    )
    return {
        "sha": _git("rev-parse", "HEAD"),
        "pybasin_src_tree": _git("rev-parse", "HEAD:packages/pybasin/src"),
        "dirty": dirty,
    }


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def machine_info(device: str) -> dict[str, Any]:
    """Host, CPU, GPU (for a CUDA run), thread counts and library versions."""
    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "cpu": _cpu_model(),
        "logical_cpus": torch.multiprocessing.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
    }
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name()
        info["cuda"] = torch.version.cuda
    return info


def provenance(device: str) -> dict[str, Any]:
    return {
        "machine": machine_info(device),
        "git": git_info(),
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
