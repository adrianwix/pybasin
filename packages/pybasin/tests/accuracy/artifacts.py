"""Documentation artifacts for package-level numerical-accuracy studies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from test_support import (
    BasinFractionComparison,
    ClassificationMetrics,
    ExecutionTarget,
    artifact_provenance,
    source_revision,
)


@dataclass
class AccuracyComparison:
    """Serializable evidence from one implementation/reference comparison."""

    system_name: str
    method_name: str
    execution_target: ExecutionTarget
    classification_metrics: ClassificationMetrics
    basins: list[BasinFractionComparison]
    reference_name: str = "Attractors.jl"

    @property
    def case_id(self) -> str:
        """Stable artifact identifier used by documentation macros."""
        return f"{self.system_name}_{self.method_name}_{self.execution_target.name.lower()}"

    def to_dict(self) -> dict[str, object]:
        """Return the JSON-serializable comparison; the target is recorded in the provenance."""
        return {
            "system_name": self.system_name,
            "method_name": self.method_name,
            "reference_name": self.reference_name,
            "classification_metrics": self.classification_metrics.to_dict(),
            "attractors": [basin.to_dict() for basin in self.basins],
        }


class AccuracyArtifactCollector:
    """Collect accuracy comparisons and write stable documentation inputs.

    :param output_dir: Published directory the JSON records are written to.
    :param project_root: Git working tree whose revision the records name.
    """

    def __init__(self, output_dir: Path, project_root: Path) -> None:
        self.output_dir = output_dir
        self.project_root = project_root
        self.comparisons: list[AccuracyComparison] = []

    def add(self, comparison: AccuracyComparison) -> None:
        """Queue one comparison for export after a successful test session."""
        self.comparisons.append(comparison)

    def write(self) -> None:
        """Write every queued comparison as formatted JSON with its ``provenance``."""
        revision = source_revision(self.project_root, [self.output_dir])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for comparison in self.comparisons:
            provenance = artifact_provenance(
                execution_target=comparison.execution_target, revision=revision
            )
            output_path = self.output_dir / f"{comparison.case_id}_comparison.json"
            record = {**comparison.to_dict(), "provenance": provenance}
            output_path.write_text(json.dumps(record, indent=2) + "\n")
