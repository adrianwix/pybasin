import json
import subprocess
from pathlib import Path

import numpy as np
from test_support import (
    ExecutionTarget,
    compute_basin_fraction_comparisons,
    compute_classification_metrics,
)

from accuracy.artifacts import AccuracyArtifactCollector, AccuracyComparison


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_written_record_carries_the_root_artifact_provenance(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "source.py").write_text("x = 1\n")
    _git(tmp_path, "add", ".")
    _git(
        tmp_path,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.com",
        "commit",
        "-q",
        "-m",
        "initial",
    )
    reference = np.array([0, 0, 1, 1])
    predicted = np.array([0, 0, 1, 0])
    collector = AccuracyArtifactCollector(tmp_path / "results", tmp_path)
    collector.add(
        AccuracyComparison(
            system_name="toy",
            method_name="histogram",
            execution_target=ExecutionTarget.CPU,
            classification_metrics=compute_classification_metrics(reference, predicted),
            basins=compute_basin_fraction_comparisons(reference, predicted),
        )
    )

    collector.write()

    record = json.loads((tmp_path / "results" / "toy_histogram_cpu_comparison.json").read_text())
    provenance = record["provenance"]
    assert set(provenance) == {
        "execution_target",
        "device",
        "source_commit",
        "source_tree_modified",
        "generated",
    }
    assert provenance["execution_target"] == "cpu"
    assert provenance["source_commit"] == _git(tmp_path, "rev-parse", "HEAD")
    assert provenance["source_tree_modified"] is False
    assert "execution_target" not in record
