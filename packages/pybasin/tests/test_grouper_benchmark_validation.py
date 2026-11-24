"""Functional checks for grouper benchmark validation and workload metadata."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import torch

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def load_benchmark(name: str) -> ModuleType:
    path = BENCHMARKS / name / "benchmark_pybasin.py"
    spec = importlib.util.spec_from_file_location(f"benchmark_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(params=["histogram", "pairwise"])
def grouper_benchmark(request: pytest.FixtureRequest) -> ModuleType:
    return load_benchmark(request.param)


def valid_labels(grouper_benchmark: ModuleType) -> torch.Tensor:
    if "histogram" in grouper_benchmark.__name__:
        return torch.tensor([0] * 45 + [1] * 55)
    return torch.tensor([0] * 34 + [1] * 33 + [2] * 33)


def test_small_sample_validation(grouper_benchmark: ModuleType) -> None:
    labels = valid_labels(grouper_benchmark)
    assert grouper_benchmark.validate_labels(labels, 100)
    assert not grouper_benchmark.validate_labels(labels[:-1], 100)
    labels[0] = -1
    assert not grouper_benchmark.validate_labels(labels, 100)
    assert not grouper_benchmark.validate_labels(torch.zeros(100, dtype=torch.int64), 100)


def test_every_round_is_validated(
    grouper_benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid = valid_labels(grouper_benchmark)
    invalid = valid.clone()
    invalid[0] = -1
    calls: list[int] = []

    def run_pipeline(n: int, seed: int, device: str) -> torch.Tensor:
        calls.append(seed)
        return valid if seed == 1 else invalid

    monkeypatch.setattr(grouper_benchmark, "run_pipeline", run_pipeline)
    assert grouper_benchmark.run_benchmark(100, "cpu") is None
    assert calls == [1, 2]


def test_stale_workload_rejected(
    grouper_benchmark: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"num_rounds": 5, "benchmarks": []}))

    def results_path(device: str) -> Path:
        return path

    monkeypatch.setattr(grouper_benchmark, "results_path", results_path)
    with pytest.raises(ValueError, match="archive the old file and rerun"):
        grouper_benchmark.load_existing_results("cpu")


def test_pairwise_sampler_uses_full_square() -> None:
    grouper_benchmark = load_benchmark("pairwise")
    n, seed = 1000, 42
    actual = grouper_benchmark.sample_initial_conditions(n, seed, "cpu")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    expected = torch.empty(n, 2, dtype=torch.float64).uniform_(-2, 2, generator=generator)
    assert torch.equal(actual[:, :2], expected)
    assert torch.count_nonzero(actual[:, 2:]) == 0
    angles = torch.arange(1, 4, dtype=torch.float64) * (2 * torch.pi / 3)
    magnets = torch.stack((torch.cos(angles), torch.sin(angles)), dim=1)
    assert torch.any(torch.cdist(expected, magnets) < 0.15)
