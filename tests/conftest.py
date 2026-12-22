"""Test configuration and fixtures for pybasin tests."""

from __future__ import annotations

import tests._jax_env  # noqa: F401  # pyright: ignore[reportUnusedImport]

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest
from test_support import ExecutionTarget, artifact_provenance, source_revision

from tests.integration.artifact_generator import (
    PROJECT_ROOT,
    PUBLISHED_DIRECTORIES,
    ArtifactDirectories,
    generate_parameter_sweep_artifacts,
    generate_single_point_artifacts,
    generate_unsupervised_artifacts,
)

if TYPE_CHECKING:
    from pybasin.basin_stability_estimator import BasinStabilityEstimator
    from pybasin.basin_stability_study import BasinStabilityStudy
    from tests.integration.test_helpers import ComparisonResult, UnsupervisedComparisonResult


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "no_artifacts: mark test to skip artifact generation (validation tests with small N)",
    )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add --generate-artifacts command line option."""
    parser.addoption(
        "--generate-artifacts",
        action="store_true",
        default=False,
        help="Generate documentation artifacts (JSON and plots) after tests pass",
    )


@dataclass
class ArtifactEntry:
    """Entry for artifact collection.

    :ivar bse: BasinStabilityEstimator instance (for single-point tests).
    :ivar bs_study: BasinStabilityStudy instance (for parameter sweep tests).
    :ivar comparison: Single ComparisonResult (for single-point tests).
    :ivar comparisons: List of ComparisonResult (for parameter sweep tests).
    :ivar parameter_name: Short name of the swept parameter (for parameter sweep tests).
    :ivar unsupervised_comparison: UnsupervisedComparisonResult (for unsupervised tests).
    :ivar trajectory_state: State variable index for trajectory plot.
    :ivar trajectory_x_limits: X-axis limits (x_min, x_max) for trajectory plot.
    :ivar trajectory_y_limits: Y-axis limits (y_min, y_max) for trajectory plot.
    :ivar phase_space_axes: Tuple (x_var, y_var) for 2D phase space plot.
    :ivar interval: x-axis scale for parameter sweep plots.
    :ivar skip_orbit_diagram: Skip orbit diagram generation for this entry.
    :ivar hidden_state_space_labels: Attractor labels to hide from the state space legend.
    :ivar trajectory_y_ticks: Explicit y-axis tick values for trajectory subplots.
    :ivar gpu: Whether this entry came from a GPU-only pipeline test. Written to separate
        ``*_gpu``-suffixed artifact files so it never overwrites the CPU-forced regression
        artifacts sharing the same system/case name.
    """

    bse: BasinStabilityEstimator | None = None
    bs_study: BasinStabilityStudy | None = None
    comparison: ComparisonResult | None = None
    comparisons: list[ComparisonResult] | None = None
    parameter_name: str | None = None
    unsupervised_comparison: UnsupervisedComparisonResult | None = None
    trajectory_state: int = 0
    trajectory_x_limits: tuple[float, float] | dict[str, tuple[float, float]] | None = None
    trajectory_y_limits: tuple[float, float] | dict[str, tuple[float, float]] | None = None
    phase_space_axes: tuple[int, int] | None = None
    interval: Literal["linear", "log"] = "linear"
    skip_orbit_diagram: bool = False
    hidden_state_space_labels: list[str] | None = None
    hidden_phase_space_labels: list[str] | None = None
    trajectory_y_ticks: list[float] | None = None
    gpu: bool = False


class ArtifactCollector:
    """Collects artifacts from tests for later generation."""

    def __init__(self) -> None:
        self.entries: list[ArtifactEntry] = []

    def add_single_point(
        self,
        bse: BasinStabilityEstimator,
        comparison: ComparisonResult,
        trajectory_state: int = 0,
        trajectory_x_limits: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
        trajectory_y_limits: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
        phase_space_axes: tuple[int, int] | None = None,
        hidden_state_space_labels: list[str] | None = None,
        hidden_phase_space_labels: list[str] | None = None,
        trajectory_y_ticks: list[float] | None = None,
        gpu: bool = False,
    ) -> None:
        """Add a single-point test result.

        :param bse: The BasinStabilityEstimator instance with results.
        :param comparison: The comparison result with validation metrics.
        :param trajectory_state: State variable index for trajectory plot.
        :param trajectory_x_limits: X-axis limits for trajectory plot.
        :param trajectory_y_limits: Y-axis limits for trajectory plot.
        :param phase_space_axes: Tuple (x_var, y_var) for 2D phase space plot.
        :param hidden_state_space_labels: Attractor labels to hide from the state space legend.
        :param hidden_phase_space_labels: Attractor labels to hide from the phase space plot.
        :param trajectory_y_ticks: Explicit y-axis tick values for trajectory subplots.
        :param gpu: Whether this result came from a GPU-only pipeline test.
        """
        self.entries.append(
            ArtifactEntry(
                bse=bse,
                comparison=comparison,
                trajectory_state=trajectory_state,
                trajectory_x_limits=trajectory_x_limits,
                trajectory_y_limits=trajectory_y_limits,
                phase_space_axes=phase_space_axes,
                hidden_state_space_labels=hidden_state_space_labels,
                hidden_phase_space_labels=hidden_phase_space_labels,
                trajectory_y_ticks=trajectory_y_ticks,
                gpu=gpu,
            )
        )

    def add_parameter_sweep(
        self,
        bs_study: BasinStabilityStudy,
        comparisons: list[ComparisonResult],
        parameter_name: str,
        interval: Literal["linear", "log"] = "linear",
        skip_orbit_diagram: bool = False,
        gpu: bool = False,
    ) -> None:
        """Add a parameter sweep test result.

        :param bs_study: The BasinStabilityStudy instance with results.
        :param comparisons: List of ComparisonResult for each parameter point.
        :param parameter_name: Short name of the swept parameter, e.g. ``"T"`` or ``"rtol"``.
        :param interval: x-axis scale for parameter sweep plots.
        :param skip_orbit_diagram: Skip orbit diagram generation.
        :param gpu: Whether this result came from a GPU-only pipeline test.
        """
        self.entries.append(
            ArtifactEntry(
                bs_study=bs_study,
                parameter_name=parameter_name,
                comparisons=comparisons,
                interval=interval,
                skip_orbit_diagram=skip_orbit_diagram,
                gpu=gpu,
            )
        )

    def add_unsupervised(
        self,
        bse: BasinStabilityEstimator,
        comparison: UnsupervisedComparisonResult,
        trajectory_state: int = 0,
        trajectory_x_limits: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
        trajectory_y_limits: tuple[float, float] | dict[str, tuple[float, float]] | None = None,
        phase_space_axes: tuple[int, int] | None = None,
        hidden_state_space_labels: list[str] | None = None,
        hidden_phase_space_labels: list[str] | None = None,
        trajectory_y_ticks: list[float] | None = None,
        gpu: bool = False,
    ) -> None:
        """Add an unsupervised clustering test result.

        :param bse: The BasinStabilityEstimator instance with results.
        :param comparison: The unsupervised comparison result with cluster metrics.
        :param trajectory_state: State variable index for trajectory plot.
        :param trajectory_x_limits: X-axis limits for trajectory plot.
        :param trajectory_y_limits: Y-axis limits for trajectory plot.
        :param phase_space_axes: Tuple (x_var, y_var) for 2D phase space plot.
        :param hidden_state_space_labels: Attractor labels to hide from the state space legend.
        :param hidden_phase_space_labels: Attractor labels to hide from the phase space plot.
        :param trajectory_y_ticks: Explicit y-axis tick values for trajectory subplots.
        :param gpu: Whether this result came from a GPU-only pipeline test.
        """
        self.entries.append(
            ArtifactEntry(
                bse=bse,
                unsupervised_comparison=comparison,
                trajectory_state=trajectory_state,
                trajectory_x_limits=trajectory_x_limits,
                trajectory_y_limits=trajectory_y_limits,
                phase_space_axes=phase_space_axes,
                hidden_state_space_labels=hidden_state_space_labels,
                hidden_phase_space_labels=hidden_phase_space_labels,
                trajectory_y_ticks=trajectory_y_ticks,
                gpu=gpu,
            )
        )


_artifact_collector: ArtifactCollector | None = None


@pytest.fixture(scope="session")
def artifact_collector(request: pytest.FixtureRequest) -> ArtifactCollector | None:
    """Session-scoped fixture for collecting artifacts.

    Returns None if --generate-artifacts is not set.
    """
    global _artifact_collector
    if request.config.getoption("--generate-artifacts"):
        _artifact_collector = ArtifactCollector()
        return _artifact_collector
    return None


def _entry_label(entry: ArtifactEntry) -> str:
    if entry.comparison is not None:
        return entry.comparison.system_name
    if entry.unsupervised_comparison is not None:
        return entry.unsupervised_comparison.system_name
    if entry.comparisons:
        return entry.comparisons[0].system_name
    return "<unknown>"


def _publish(staging: ArtifactDirectories, published: ArtifactDirectories) -> None:
    """Move every staged file into the matching published directory."""
    published.ensure()
    for source_dir, target_dir in staging.pairs(published):
        if not source_dir.exists():
            continue
        for path in sorted(source_dir.iterdir()):
            shutil.move(str(path), str(target_dir / path.name))
            print(f"  Published: {target_dir / path.name}")


def _generate_entry(
    entry: ArtifactEntry,
    artifact_suffix: str,
    gpu_tag: str,
    directories: ArtifactDirectories,
    provenance: dict[str, object],
) -> None:
    if entry.bse is not None and entry.comparison is not None:
        print(f"\n📊 {entry.comparison.system_name} - {entry.comparison.case_name}{gpu_tag}")
        generate_single_point_artifacts(
            entry.bse,
            entry.comparison,
            trajectory_state=entry.trajectory_state,
            trajectory_x_limits=entry.trajectory_x_limits,
            trajectory_y_limits=entry.trajectory_y_limits,
            phase_space_axes=entry.phase_space_axes,
            hidden_state_space_labels=entry.hidden_state_space_labels,
            hidden_phase_space_labels=entry.hidden_phase_space_labels,
            trajectory_y_ticks=entry.trajectory_y_ticks,
            artifact_suffix=artifact_suffix,
            directories=directories,
            provenance=provenance,
        )
    elif entry.bse is not None and entry.unsupervised_comparison is not None:
        print(
            f"\n📊 {entry.unsupervised_comparison.system_name} - "
            f"{entry.unsupervised_comparison.case_name} (unsupervised){gpu_tag}"
        )
        generate_unsupervised_artifacts(
            entry.bse,
            entry.unsupervised_comparison,
            trajectory_state=entry.trajectory_state,
            trajectory_x_limits=entry.trajectory_x_limits,
            trajectory_y_limits=entry.trajectory_y_limits,
            phase_space_axes=entry.phase_space_axes,
            hidden_state_space_labels=entry.hidden_state_space_labels,
            hidden_phase_space_labels=entry.hidden_phase_space_labels,
            trajectory_y_ticks=entry.trajectory_y_ticks,
            artifact_suffix=artifact_suffix,
            directories=directories,
            provenance=provenance,
        )
    elif (
        entry.bs_study is not None
        and entry.comparisons is not None
        and entry.parameter_name is not None
    ):
        system_name = entry.comparisons[0].system_name
        case_name = entry.comparisons[0].case_name
        print(f"\n📊 {system_name} - {case_name} (parameter sweep){gpu_tag}")
        generate_parameter_sweep_artifacts(
            entry.bs_study,
            entry.comparisons,
            parameter_name=entry.parameter_name,
            interval=entry.interval,
            skip_orbit_diagram=entry.skip_orbit_diagram,
            artifact_suffix=artifact_suffix,
            directories=directories,
            provenance=provenance,
        )


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Generate artifacts after all tests complete successfully."""
    global _artifact_collector

    if _artifact_collector is None:
        return

    if exitstatus != 0:
        print("\n⚠️  Tests failed, skipping artifact generation")
        return

    if not _artifact_collector.entries:
        print("\n⚠️  No artifacts collected")
        return

    print(f"\n{'=' * 60}")
    print("Generating documentation artifacts...")
    print(f"{'=' * 60}")

    revision = source_revision(
        PROJECT_ROOT,
        (
            PUBLISHED_DIRECTORIES.results,
            PUBLISHED_DIRECTORIES.thesis_case_studies,
            PUBLISHED_DIRECTORIES.docs_assets,
        ),
    )
    failed_entries: list[str] = []
    for entry in _artifact_collector.entries:
        artifact_suffix = "_gpu" if entry.gpu else ""
        gpu_tag = " (GPU)" if entry.gpu else ""
        provenance = artifact_provenance(
            execution_target=ExecutionTarget.GPU if entry.gpu else ExecutionTarget.CPU,
            revision=revision,
        )
        # Each entry is written to a staging directory and published only once every
        # file of the entry exists, so a failure never leaves a new JSON next to stale
        # plots.
        with tempfile.TemporaryDirectory(prefix="pybasin-artifacts-") as staging_root:
            staging = ArtifactDirectories(
                results=Path(staging_root) / "results",
                thesis_case_studies=Path(staging_root) / "case_studies",
                docs_assets=Path(staging_root) / "docs_assets",
            )
            try:
                _generate_entry(entry, artifact_suffix, gpu_tag, staging, provenance)
            except Exception as exc:  # noqa: BLE001
                # One entry's plotting bug must not block every other case study's
                # artifacts from being generated in the same session.
                label = _entry_label(entry)
                print(f"\n⚠️  Artifact generation failed for {label}{gpu_tag}: {exc}")
                failed_entries.append(f"{label}{gpu_tag}")
                continue
            _publish(staging, PUBLISHED_DIRECTORIES)

    print(f"\n{'=' * 60}")
    if failed_entries:
        print(f"⚠️  Artifact generation completed with failures: {', '.join(failed_entries)}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
    else:
        print("✅ Artifact generation complete")
    print(f"{'=' * 60}\n")
