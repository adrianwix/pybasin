"""Checks of the grouping benchmark's label validation, sampling loop and result checks."""

import importlib
import json
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE_PREFIX = "packages.pybasin.benchmarks.grouping"


@pytest.fixture(scope="module")
def grouping() -> Iterator[dict[str, ModuleType]]:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        yield {
            name: importlib.import_module(f"{MODULE_PREFIX}.{name}")
            for name in ("settings", "common", "benchmark_pybasin", "compare")
        }
    finally:
        sys.path.remove(str(REPO_ROOT))


MAGNETIC_FEATURES = np.array(
    [[0.99, 0.0], [-0.495, 0.858], [-0.495, -0.858], [0.99, 1e-5]], dtype=np.float64
)
"""Final positions at the three magnetic-pendulum equilibria."""

MAGNETIC_HISTOGRAM_LABELS = np.array([3, 4, 0, 3])
"""`HistogramClusterer` labels of `MAGNETIC_FEATURES` with the case-study bin edges."""


def test_label_mismatches_counts_differing_rows_and_whole_length_mismatches(
    grouping: dict[str, ModuleType],
) -> None:
    mismatches = grouping["common"].label_mismatches
    assert mismatches(np.array([0, 1, 2]), np.array([0, 1, 2])) == 0
    assert mismatches(np.array([0, 1, 2]), np.array([0, 2, 2])) == 1
    assert mismatches(np.array([0, 1]), np.array([0, 1, 2])) == 3


class FakeClock:
    def __init__(self, call_duration: float) -> None:
        self.now = 0.0
        self.call_duration = call_duration

    def __call__(self) -> float:
        return self.now

    def call(self) -> None:
        self.now += self.call_duration


def test_sampling_discards_one_warm_up_call_and_stops_once_budget_and_minimum_are_met(
    grouping: dict[str, ModuleType],
) -> None:
    clock = FakeClock(call_duration=1.0)
    times = grouping["benchmark_pybasin"].sample_times(
        clock.call, seconds=2.5, max_samples=100, min_samples=2, clock=clock
    )
    assert times == [1.0, 1.0, 1.0]
    assert clock.now == 4.0


def test_sampling_takes_the_minimum_sample_count_when_one_call_exceeds_the_budget(
    grouping: dict[str, ModuleType],
) -> None:
    clock = FakeClock(call_duration=10.0)
    times = grouping["benchmark_pybasin"].sample_times(
        clock.call, seconds=1.0, max_samples=100, min_samples=5, clock=clock
    )
    assert len(times) == 5


def test_sampling_stops_at_the_maximum_sample_count(grouping: dict[str, ModuleType]) -> None:
    clock = FakeClock(call_duration=1e-6)
    times = grouping["benchmark_pybasin"].sample_times(
        clock.call, seconds=10.0, max_samples=7, min_samples=1, clock=clock
    )
    assert len(times) == 7


@pytest.fixture(params=["histogram_searchsorted", "histogram_arithmetic"])
def magnetic_run(
    request: pytest.FixtureRequest,
    grouping: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[ModuleType, dict[int, np.ndarray]]:
    """`benchmark_pybasin` on four magnetic-pendulum rows, one histogram lookup only,
    results in ``tmp_path`` and raw samples in ``tmp_path / "raw"``. The returned reference
    labels can be edited by the test."""
    module = grouping["benchmark_pybasin"]
    grouper: str = request.param
    reference = {4: MAGNETIC_HISTOGRAM_LABELS.copy()}
    monkeypatch.setattr(module, "SIZES", [4])
    monkeypatch.setattr(module, "GROUPERS", (grouper,))
    monkeypatch.setattr(module, "TIMING", {"seconds": 0.0, "max_samples": 3, "min_samples": 3})

    def load_features(case: str) -> tuple[np.ndarray, str]:
        return MAGNETIC_FEATURES, "sha"

    def load_reference_labels(case: str) -> dict[str, dict[int, np.ndarray]]:
        return {grouper: reference}

    def result_path(implementation: str, device: str, threads: int, case: str) -> Path:
        return tmp_path / f"{case}.json"

    def raw_samples_path(implementation: str, device: str, threads: int, case: str) -> Path:
        return tmp_path / "raw" / f"{case}.json"

    monkeypatch.setattr(module, "load_features", load_features)
    monkeypatch.setattr(module, "load_reference_labels", load_reference_labels)
    monkeypatch.setattr(module, "result_path", result_path)
    monkeypatch.setattr(module, "raw_samples_path", raw_samples_path)
    return module, reference


def test_label_difference_exits_nonzero_before_writing_results(
    magnetic_run: tuple[ModuleType, dict[int, np.ndarray]], tmp_path: Path
) -> None:
    module, reference = magnetic_run
    reference[4][3] = 0
    status = module.main(["--device", "cpu", "--threads", "1", "--case", "magnetic_pendulum"])
    assert status == 1
    assert list(tmp_path.iterdir()) == []


def test_matching_labels_are_timed_and_summaries_written_apart_from_raw_samples(
    magnetic_run: tuple[ModuleType, dict[int, np.ndarray]], tmp_path: Path
) -> None:
    module, _ = magnetic_run
    (grouper,) = module.GROUPERS
    status = module.main(["--device", "cpu", "--threads", "1", "--case", "magnetic_pendulum"])
    assert status == 0
    result = json.loads((tmp_path / "magnetic_pendulum.json").read_text())
    assert result["threads"] == result["machine"]["torch_threads"] == 1
    (point,) = result["points"]
    assert (point["grouper"], point["n"], point["labels_match_reference"]) == (grouper, 4, True)
    assert "times_s" not in point
    assert point["summary_s"]["n_samples"] == 3
    raw = json.loads((tmp_path / "raw" / "magnetic_pendulum.json").read_text())
    (raw_point,) = raw["points"]
    assert (raw_point["grouper"], raw_point["n"], len(raw_point["times_s"])) == (grouper, 4, 3)
    assert min(raw_point["times_s"]) == point["summary_s"]["min"]


def fake_result(
    grouping: dict[str, ModuleType], implementation: str, device: str, threads: int, case: str
) -> dict[str, Any]:
    settings = grouping["settings"]
    machine: dict[str, Any] = {"hostname": "host"}
    machine["julia_threads" if implementation == "Attractors.jl" else "torch_threads"] = threads
    return {
        "implementation": implementation,
        "device": device,
        "threads": threads,
        "case": case,
        "case_settings": settings.CASES[case],
        "timing": settings.TIMING,
        "features_sha256": f"sha-{case}",
        "git": {"sha": "abc", "dirty": False},
        "machine": machine,
        "points": [
            {
                "grouper": grouper,
                "n": n,
                "first_call_s": 0.1,
                "labels_match_reference": True,
                "summary_s": {"n_samples": 10},
            }
            for grouper in settings.GROUPERS
            for n in settings.SIZES
        ],
    }


@pytest.fixture
def complete_results(grouping: dict[str, ModuleType]) -> dict[Path, dict[str, Any] | None]:
    compare = grouping["compare"]
    results: dict[Path, dict[str, Any] | None] = {}
    for impl, device, threads in compare.expected_runs(skip_cuda=False):
        for case in grouping["settings"].CASES:
            name = "Attractors.jl" if impl == "julia" else "pybasin"
            path = grouping["common"].result_path(impl, device, threads, case)
            results[path] = fake_result(grouping, name, device, threads, case)
    return results


def test_complete_consistent_results_have_no_problems(
    grouping: dict[str, ModuleType], complete_results: dict[Path, dict[str, Any] | None]
) -> None:
    assert grouping["compare"].check_results(complete_results) == []


Results = dict[Path, dict[str, Any] | None]


def first_result(results: Results) -> dict[str, Any]:
    result = next(iter(results.values()))
    assert result is not None
    return result


def drop_first_file(results: Results) -> None:
    results[next(iter(results))] = None


def drop_a_point(results: Results) -> None:
    first_result(results)["points"].pop()


def time_another_matrix(results: Results) -> None:
    first_result(results)["features_sha256"] = "other"


def run_another_commit(results: Results) -> None:
    first_result(results)["git"]["sha"] = "def"


def run_with_local_changes(results: Results) -> None:
    first_result(results)["git"]["dirty"] = True


def run_on_another_host(results: Results) -> None:
    first_result(results)["machine"]["hostname"] = "other"


def fail_label_check(results: Results) -> None:
    first_result(results)["points"][0]["labels_match_reference"] = False


def take_no_samples(results: Results) -> None:
    first_result(results)["points"][0]["summary_s"]["n_samples"] = 0


def mislabel_threads(results: Results) -> None:
    first_result(results)["threads"] += 1


def change_timing_budget(results: Results) -> None:
    first_result(results)["timing"] = {}


@pytest.mark.parametrize(
    ("corrupt", "problem"),
    [
        (drop_first_file, "missing:"),
        (drop_a_point, "missing"),
        (time_another_matrix, "different feature matrices"),
        (run_another_commit, "more than one commit"),
        (run_with_local_changes, "local changes"),
        (run_on_another_host, "more than one host"),
        (fail_label_check, "labels differ"),
        (take_no_samples, "too few samples"),
        (mislabel_threads, "thread count"),
        (change_timing_budget, "timing budget"),
    ],
)
def test_each_incomplete_or_inconsistent_result_is_reported(
    grouping: dict[str, ModuleType],
    complete_results: Results,
    corrupt: Callable[[Results], None],
    problem: str,
) -> None:
    corrupt(complete_results)
    problems = grouping["compare"].check_results(complete_results)
    assert any(problem in p for p in problems), problems


def test_compare_writes_no_plot_when_results_are_missing(
    grouping: dict[str, ModuleType], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    compare = grouping["compare"]

    def result_path(implementation: str, device: str, threads: int, case: str) -> Path:
        return tmp_path / f"{implementation}_{device}_t{threads}_{case}.json"

    monkeypatch.setattr(compare, "result_path", result_path)
    monkeypatch.setattr(compare, "DOCS_ASSETS_DIR", tmp_path / "docs")
    assert compare.main([]) == 1
    assert not (tmp_path / "docs").exists()
