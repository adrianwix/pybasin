"""Shared drivers for the root case-study regression tests.

Each root case study stores pybasin's own labels for a fixed set of initial conditions
(a CSV per run) together with the resulting basin fractions (a JSON per case). The
drivers rerun pybasin on those initial conditions on the requested execution target and
compare the paired labels with the stored ones.

Acceptance checks
-----------------
:func:`assert_regression_checks` applies the same checks to CPU and GPU reruns:

- every class fraction within :func:`regression_atol` of the stored fraction;
- MCC of at least ``MIN_MCC`` wherever MCC is defined;
- the paired z-scores of all checked class fractions of one test within one Bonferroni
  limit (``assert_basin_fractions_consistent``), so the disagreements with the stored
  labels do not shift any fraction systematically.

The stored labels come from CPU runs. A test can name parameter points whose GPU reruns
are recorded and not asserted, with a :class:`GpuExemption` declared in that test. It
does so only where its case study gives a reason the GPU labels need not reproduce the
stored CPU labels at those points; the test's docstring and the case-study page state
the reason. At an exempt point the artifacts keep the fractions, z-scores and MCC of the
GPU rerun together with the reason.

Test Naming Convention:
-----------------------
- test_baseline: Test with default/reference system parameters
- test_parameter_<name>: Test varying a specific system parameter (e.g., test_parameter_T, test_parameter_sigma, test_parameter_v_d)
- test_n<value>: Seeded random-sampling test with small N (e.g., test_n50, test_n200)
- test_hyperparameter_<name>: Test varying a hyperparameter (e.g., test_hyperparameter_n, test_hyperparameter_rtol)

System parameter tests vary dynamical system parameters (period T, sigma, velocity v_d,
etc.). Hyperparameter tests vary method settings (N, solver tolerance) independent of
the dynamical system. Both use the same checks.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
from test_support import (
    BasinFractionComparison,
    ClassificationMetrics,
    ExecutionTarget,
    assert_basin_fractions_consistent,
    assert_basin_stability_matches,
    assert_predictor_used_backend,
    bonferroni_z_limit,
    compute_basin_fraction_comparisons,
    compute_classification_metrics,
    sampling_errors,
)

from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.basin_stability_study import BasinStabilityStudy
from pybasin.samplers import CsvSampler
from pybasin.study_params import StudyParams, ZipStudyParams
from pybasin.types import SetupProperties
from pybasin.utils import set_seed

MIN_MCC = 0.98
"""Smallest accepted MCC between a rerun's labels and the stored labels.

MCC is the label-level check: it fails when labels move between classes in a way that
leaves every fraction unchanged, such as two classes trading their samples. 0.98 is the
project's acceptance level for label agreement, a chosen level, not a derived bound.
"""


def regression_atol(sample_count: int) -> float:
    """Largest accepted difference between a rerun's basin fraction and the stored one.

    The stored labels were produced by pybasin on CPU. A CPU rerun on another machine, or
    a GPU rerun with its different rounding, can move an initial condition that sits on a
    basin boundary to the neighbouring basin, so the check allows one sample, or 0.1
    percentage points when that is more than one sample.

    :param sample_count: Number of initial conditions behind the fraction.
    :return: Absolute tolerance on the basin fraction.
    """
    return max(1.0 / sample_count, 0.001)


@dataclass(frozen=True)
class GpuExemption:
    """Parameter points of one test whose GPU reruns are recorded and not asserted.

    :ivar parameter_values: The exempt parameter points; each must be a point of the test.
    :ivar reason: Why the GPU labels at these points need not reproduce the stored CPU
        labels. It is written to the artifacts of the exempt points.
    """

    parameter_values: tuple[float, ...]
    reason: str

    def covers(self, parameter_value: float | None) -> bool:
        """Whether ``parameter_value`` is one of the exempt points."""
        return parameter_value is not None and any(
            math.isclose(float(parameter_value), value, rel_tol=1e-9)
            for value in self.parameter_values
        )


class SetupFunction(Protocol):
    """Case-study setup function with an explicit device override."""

    def __call__(self, device: str | None = None) -> SetupProperties: ...


@dataclass
class UnsupervisedBasinFractionComparison(BasinFractionComparison):
    """Paired basin-fraction comparison for one attractor found by unsupervised clustering.

    :ivar dbscan_label: Original DBSCAN cluster label (numeric string).
    :ivar cluster_size: Total trajectories in this cluster.
    :ivar majority_count: Trajectories agreeing with majority template.
    :ivar purity: Fraction agreeing with majority (majority_count / cluster_size).
    """

    dbscan_label: str = ""
    cluster_size: int = 0
    majority_count: int = 0
    purity: float = 0.0

    def to_dict(self) -> dict[str, str | int | float]:
        """Return JSON-serializable basin-fraction and cluster-purity evidence."""
        return {
            **super().to_dict(),
            "dbscan_label": self.dbscan_label,
            "cluster_size": self.cluster_size,
            "majority_count": self.majority_count,
            "purity": self.purity,
        }


@dataclass
class PublishedValueComparison:
    """A pybasin basin fraction shown next to a published value it is not tested against.

    :ivar quantity: Which pybasin fraction is shown, e.g. ``"synchronized"``.
    :ivar sample_count: Number of initial conditions behind the pybasin fraction.
    :ivar actual_count: Initial conditions pybasin counts towards ``quantity``.
    :ivar published_bs: The published basin stability.
    """

    quantity: str
    sample_count: int
    actual_count: int
    published_bs: float

    @property
    def actual_bs(self) -> float:
        """pybasin's fraction."""
        return self.actual_count / self.sample_count

    @property
    def actual_e_abs(self) -> float:
        """Absolute binomial sampling error of ``actual_bs``."""
        return sampling_errors(self.actual_bs, self.sample_count)[0]

    def to_dict(self) -> dict[str, str | int | float]:
        """Return JSON-serializable evidence."""
        return {
            "quantity": self.quantity,
            "sample_count": self.sample_count,
            "actual_count": self.actual_count,
            "actual_bs": self.actual_bs,
            "actual_e_abs": self.actual_e_abs,
            "published_bs": self.published_bs,
            "difference": self.actual_bs - self.published_bs,
        }


@dataclass
class ComparisonResult:
    """Comparison result for a case study or parameter point.

    :ivar system_name: Name of the dynamical system (e.g., "pendulum", "duffing").
    :ivar case_name: Name of the case (e.g., "case1", "case2").
    :ivar attractors: Paired comparisons with the stored labels, one per class.
    :ivar uncertainty_sigma_limit: z limit the test applied to the paired z-scores in
        ``attractors``; None when there are no paired comparisons or they are not
        asserted.
    :ivar parameter_value: Parameter value for parameter sweep tests (None for single-point).
    :ivar classification_metrics: Paired classification evidence, when labels are available.
    :ivar reference_name: Human-readable name for the reference labels.
    :ivar published: pybasin fractions shown next to published values without a check.
    :ivar published_reference_name: Citation of the published values.
    :ivar gpu_exemption: Reason this GPU rerun's comparisons are recorded and not
        asserted (see :class:`GpuExemption`); None when they are asserted.
    """

    system_name: str
    case_name: str
    attractors: list[BasinFractionComparison]
    uncertainty_sigma_limit: float | None
    parameter_value: float | None = None
    classification_metrics: ClassificationMetrics | None = None
    reference_name: str = "Stored pybasin reference"
    published: list[PublishedValueComparison] = field(
        default_factory=list[PublishedValueComparison]
    )
    published_reference_name: str | None = None
    gpu_exemption: str | None = None

    def to_dict(
        self,
    ) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result: dict[str, Any] = {
            "system_name": self.system_name,
            "case_name": self.case_name,
            "parameter_value": self.parameter_value,
            "reference_name": self.reference_name,
            "uncertainty_sigma_limit": self.uncertainty_sigma_limit,
            "classification_metrics": (
                self.classification_metrics.to_dict()
                if self.classification_metrics is not None
                else None
            ),
            "attractors": [a.to_dict() for a in self.attractors],
        }
        if self.gpu_exemption is not None:
            result["gpu_exemption"] = self.gpu_exemption
        if self.published:
            result["published_reference_name"] = self.published_reference_name
            result["published"] = [p.to_dict() for p in self.published]
        return result


@dataclass
class UnsupervisedComparisonResult(ComparisonResult):
    """Comparison result for unsupervised clustering case study.

    Extends ComparisonResult with cluster quality metrics.

    :ivar overall_agreement: Fraction of trajectories where DBSCAN matches KNN.
    :ivar adjusted_rand_index: ARI score comparing DBSCAN to KNN clustering.
    :ivar n_clusters_found: Number of clusters discovered by DBSCAN.
    :ivar n_clusters_expected: Number of clusters expected from reference.
    """

    attractors: list[UnsupervisedBasinFractionComparison]  # pyright: ignore[reportIncompatibleVariableOverride]
    overall_agreement: float = 0.0
    adjusted_rand_index: float = 0.0
    n_clusters_found: int = 0
    n_clusters_expected: int = 0

    def to_dict(
        self,
    ) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "system_name": self.system_name,
            "case_name": self.case_name,
            "reference_name": self.reference_name,
            "uncertainty_sigma_limit": self.uncertainty_sigma_limit,
            "n_clusters_found": self.n_clusters_found,
            "n_clusters_expected": self.n_clusters_expected,
            "overall_agreement": self.overall_agreement,
            "adjusted_rand_index": self.adjusted_rand_index,
            "classification_metrics": (
                self.classification_metrics.to_dict()
                if self.classification_metrics is not None
                else None
            ),
            "attractors": [a.to_dict() for a in self.attractors],
        }


def unsupervised_comparison(
    comparison: BasinFractionComparison,
    *,
    dbscan_label: str,
    cluster_size: int,
    majority_count: int,
    purity: float,
) -> UnsupervisedBasinFractionComparison:
    """Attach DBSCAN cluster-purity information to a paired basin-fraction comparison."""
    return UnsupervisedBasinFractionComparison(
        **asdict(comparison),
        dbscan_label=dbscan_label,
        cluster_size=cluster_size,
        majority_count=majority_count,
        purity=purity,
    )


def _assert_stored_fractions_match_labels(
    stored_fractions: dict[str, float],
    comparisons: list[BasinFractionComparison],
    context: str,
) -> None:
    """Check that the stored JSON fractions are the fractions of the stored labels."""
    reference = {comparison.label: comparison.reference_bs for comparison in comparisons}
    for label, stored_bs in stored_fractions.items():
        assert math.isclose(reference.get(label, 0.0), stored_bs, abs_tol=1e-12), (
            f"Stored reference for {context} is inconsistent: the JSON gives "
            f"{label!r} a fraction of {stored_bs}, the stored labels give "
            f"{reference.get(label, 0.0)}."
        )


def compare_with_stored_labels(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[ClassificationMetrics, list[BasinFractionComparison]]:
    """Pair one run's labels with the stored labels for the same initial conditions.

    :param y_true: Stored labels.
    :param y_pred: Labels of the rerun, in the same order.
    :return: Classification metrics and one paired comparison per class.
    """
    return compute_classification_metrics(y_true, y_pred), compute_basin_fraction_comparisons(
        y_true, y_pred
    )


def assert_regression_checks(
    results: Sequence[ComparisonResult],
    *,
    context: str,
    execution_target: ExecutionTarget,
    gpu_exemption: GpuExemption | None = None,
) -> None:
    """Apply the acceptance checks to one test's comparisons with the stored labels.

    Every point of ``results`` is checked on every execution target: each class fraction
    within :func:`regression_atol`, MCC of at least ``MIN_MCC`` where it is defined, and
    the paired z-scores of all checked points under one Bonferroni limit. On the GPU
    target, the points that ``gpu_exemption`` covers are not checked. Each result gets the
    z limit it was checked against, or, at an exempt point, the exemption's reason.

    :param results: Every comparison of one test, one per parameter point.
    :param context: Human-readable context for assertion messages.
    :param execution_target: Target the rerun used.
    :param gpu_exemption: Points of this test whose GPU reruns are not asserted.
    :raises AssertionError: If a check fails, or if ``gpu_exemption`` names a point the
        test does not have.
    """
    if gpu_exemption is not None:
        for value in gpu_exemption.parameter_values:
            assert any(
                result.parameter_value is not None
                and math.isclose(float(result.parameter_value), value, rel_tol=1e-9)
                for result in results
            ), f"GPU exemption for {context} names parameter {value}, which the test does not run"

    checked: list[ComparisonResult] = []
    for result in results:
        if (
            execution_target.is_gpu
            and gpu_exemption is not None
            and gpu_exemption.covers(result.parameter_value)
        ):
            result.uncertainty_sigma_limit = None
            result.gpu_exemption = gpu_exemption.reason
            continue
        checked.append(result)
        point_context = (
            context
            if result.parameter_value is None
            else f"{context} at parameter={float(result.parameter_value):.12g}"
        )
        for comparison in result.attractors:
            assert_basin_stability_matches(
                comparison.actual_bs,
                comparison.reference_bs,
                label=comparison.label,
                context=point_context,
                atol=regression_atol(comparison.sample_count),
            )
        if result.classification_metrics is not None:
            mcc = result.classification_metrics.matthews_corrcoef
            assert math.isnan(mcc) or mcc >= MIN_MCC, (
                f"MCC {mcc:.4f} < {MIN_MCC} for {point_context}"
            )

    comparisons = [comparison for result in checked for comparison in result.attractors]
    assert_basin_fractions_consistent(comparisons, context=context)
    z_limit = bonferroni_z_limit(len(comparisons)) if comparisons else None
    for result in checked:
        result.uncertainty_sigma_limit = z_limit


def run_basin_stability_test(
    json_path: Path,
    setup_function: SetupFunction,
    *,
    n: int,
    ground_truth_csv: Path,
    coordinate_columns: list[str],
    seed: int = 42,
    execution_target: ExecutionTarget = ExecutionTarget.CPU,
) -> tuple[BasinStabilityEstimator, ComparisonResult]:
    """Rerun one stored case on its stored initial conditions and compare the labels.

    :param json_path: Path to the JSON file with the stored basin fractions.
    :param setup_function: Function that returns system properties.
    :param n: Number of stored initial conditions.
    :param ground_truth_csv: CSV with the stored initial conditions and labels.
    :param coordinate_columns: Column names to use as coordinates (e.g. ``["x1", "x2"]``).
    :param seed: Random seed for any randomness left in the pipeline.
    :param execution_target: Device on which the solver, sampler, and predictor run.
        Every target reads the same initial conditions from ``ground_truth_csv``.
    :return: Tuple of (BasinStabilityEstimator, ComparisonResult).
    :raises AssertionError: If a check fails.
    """
    with open(json_path) as f:
        meta = json.load(f)
    label_map: dict[str, str] = meta.get("label_map", {})
    system_name: str = meta.get("system_name", json_path.parent.name)
    case_name: str = meta.get("case_name", "")
    expected_results: list[Any] = meta["data"]
    context = f"{system_name} {case_name} ({execution_target.value})"

    set_seed(seed)

    props = setup_function(device=execution_target.value)

    solver = props.get("solver")
    assert solver is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)

    sampler = CsvSampler(
        ground_truth_csv,
        coordinate_columns=coordinate_columns,
        label_column="label",
        device=execution_target.value,
    )
    expected_n = sum(int(result["absNumMembers"]) for result in expected_results)
    assert expected_n == n, (
        f"Ground truth N mismatch: n={n} but JSON absNumMembers sum={expected_n}"
    )
    assert sampler.n_samples == n, (
        f"Initial-condition CSV contains {sampler.n_samples} rows, expected {n}"
    )

    bse = BasinStabilityEstimator(
        n=n,
        ode_system=props["ode_system"],
        sampler=sampler,
        solver=solver,
        feature_extractor=props.get("feature_extractor"),
        predictor=props.get("estimator"),
        template_integrator=props.get("template_integrator"),
        feature_selector=None,
    )

    result = bse.run()
    assert_predictor_used_backend(bse.predictor, "gpu" if execution_target.is_gpu else "cpu")
    basin_stability = result["basin_stability"]

    assert bse.y0 is not None
    assert len(bse.y0) == n, f"Estimator used {len(bse.y0)} initial conditions, expected {n}"

    assert sampler.labels is not None
    assert bse.solution is not None and bse.solution.labels is not None, (
        "Estimator solution must have labels after estimation"
    )
    y_pred = np.array([str(label) for label in bse.solution.labels])
    stored_fractions = {
        label_map.get(str(entry["label"]), str(entry["label"])): float(entry["basinStability"])
        for entry in expected_results
    }
    metrics, comparisons = compare_with_stored_labels(sampler.labels, y_pred)
    _assert_stored_fractions_match_labels(stored_fractions, comparisons, context)

    expected_labels = {label for label, bs in stored_fractions.items() if bs > 0}
    actual_labels = {label for label, bs in basin_stability.items() if bs > 0}
    assert expected_labels == actual_labels, (
        f"Label mismatch: expected {expected_labels}, got {actual_labels}"
    )

    print("\nClassification Metrics:")
    print(f"  Matthews Correlation Coefficient: {metrics.matthews_corrcoef:.4f}")
    for label, f1 in metrics.f1_per_class.items():
        print(f"  F1 ({label}): {f1:.4f}")

    comparison_result = ComparisonResult(
        system_name=system_name,
        case_name=case_name,
        attractors=comparisons,
        classification_metrics=metrics,
        uncertainty_sigma_limit=None,
    )
    assert_regression_checks(
        [comparison_result], context=context, execution_target=execution_target
    )
    return bse, comparison_result


def run_parameter_study_test(
    json_path: Path,
    setup_function: SetupFunction,
    parameter_name: str,
    *,
    ground_truths_dir: Path,
    coordinate_columns: list[str],
    n: int | None = None,
    seed: int = 42,
    compute_orbit_data: bool = False,
    execution_target: ExecutionTarget = ExecutionTarget.CPU,
    gpu_exemption: GpuExemption | None = None,
) -> tuple[BasinStabilityStudy, list[ComparisonResult]]:
    """Rerun a stored parameter study on its stored initial conditions.

    :param json_path: Path to the JSON file with the stored basin fractions per point.
    :param setup_function: Function that returns system properties.
    :param parameter_name: Name of parameter to vary.
    :param ground_truths_dir: Directory with ``parameter_index.csv`` and one CSV of stored
        initial conditions and labels per parameter point.
    :param coordinate_columns: Column names to use as coordinates (e.g. ``["x1", "x2"]``).
    :param n: Sample count per parameter point. Defaults to the setup's ``n``; ignored
        when the sweep parameter is ``n`` itself.
    :param seed: Random seed for any randomness left in the pipeline.
    :param compute_orbit_data: Whether to compute orbit data. Pass ``True`` when
        artifact generation is active so orbit diagrams can be plotted.
    :param execution_target: Device on which the solver, sampler, and predictor run.
        Every target reads each parameter point's stored initial conditions.
    :param gpu_exemption: Points of this study whose GPU reruns are recorded and not
        asserted; see :func:`assert_regression_checks`.
    :return: Tuple of (BasinStabilityStudy, list of ComparisonResult per parameter).
    :raises AssertionError: If a check fails.
    """
    with open(json_path) as f:
        meta = json.load(f)
    label_map: dict[str, str] = meta.get("label_map", {})
    system_name: str = meta.get("system_name", json_path.parent.name)
    case_name: str = meta.get("case_name", "")
    expected_results: list[Any] = meta["data"]
    context = f"{system_name} {case_name} ({execution_target.value})"

    set_seed(seed)

    props = setup_function(device=execution_target.value)

    parameter_values_array = np.array([result["parameter"] for result in expected_results])
    label_keys: list[str] = [
        key.replace("bs_", "") for key in expected_results[0] if key.startswith("bs_")
    ]

    solver = props.get("solver")
    feature_extractor = props.get("feature_extractor")
    estimator = props.get("estimator")
    template_integrator = props.get("template_integrator")
    assert solver is not None
    assert feature_extractor is not None
    assert estimator is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)

    index_file = ground_truths_dir / "parameter_index.csv"
    assert index_file.exists(), f"parameter_index.csv not found in {ground_truths_dir}"
    index_df = pd.read_csv(index_file)  # type: ignore
    gt_csv_paths: list[Path] = []
    for param_val in parameter_values_array:
        closest_idx: int = int(
            np.argmin(
                np.abs(
                    index_df["parameter_value"].values - param_val  # type: ignore[reportUnknownMemberType, reportUnknownArgumentType]
                )
            )
        )
        csv_filename: str = str(index_df.iloc[closest_idx]["filename"])  # type: ignore[reportUnknownMemberType]
        csv_file: Path = ground_truths_dir / csv_filename
        assert csv_file.exists(), f"Ground truth CSV not found: {csv_file}"
        gt_csv_paths.append(csv_file)

    device = execution_target.value
    csv_samplers = [
        CsvSampler(p, coordinate_columns=coordinate_columns, label_column="label", device=device)
        for p in gt_csv_paths
    ]
    sampler = csv_samplers[0]
    study_params: StudyParams = ZipStudyParams(**{
        parameter_name: list(parameter_values_array),
        "sampler": csv_samplers,
    })
    effective_n: int = n if n is not None else props["n"]
    for parameter_value, csv_sampler in zip(parameter_values_array, csv_samplers, strict=True):
        expected_sample_count = int(parameter_value) if parameter_name == "n" else effective_n
        assert csv_sampler.n_samples == expected_sample_count, (
            f"Initial-condition CSV for {parameter_name}={parameter_value} contains "
            f"{csv_sampler.n_samples} rows, expected {expected_sample_count}"
        )

    bs_study = BasinStabilityStudy(
        n=effective_n,
        ode_system=props["ode_system"],
        sampler=sampler,
        solver=solver,
        feature_extractor=feature_extractor,
        estimator=estimator,
        study_params=study_params,
        template_integrator=template_integrator,
        compute_orbit_data=compute_orbit_data,
    )

    bs_study.run()
    assert_predictor_used_backend(bs_study.estimator, "gpu" if execution_target.is_gpu else "cpu")

    comparison_results: list[ComparisonResult] = []
    for i, expected in enumerate(expected_results):
        param_value = expected["parameter"]
        point_context = f"{context} at parameter={float(param_value):.12g}"

        y_true = csv_samplers[i].labels
        assert y_true is not None
        result_labels_obj = bs_study.results[i]["labels"]
        assert result_labels_obj is not None, f"Result {i} must have labels after estimation"
        y_pred = np.array([str(label) for label in result_labels_obj])

        stored_fractions = {
            label_map.get(label, label): float(expected[f"bs_{label}"]) for label in label_keys
        }
        metrics, comparisons = compare_with_stored_labels(y_true, y_pred)
        _assert_stored_fractions_match_labels(stored_fractions, comparisons, point_context)
        comparison_results.append(
            ComparisonResult(
                system_name=system_name,
                case_name=case_name,
                attractors=comparisons,
                parameter_value=param_value,
                classification_metrics=metrics,
                uncertainty_sigma_limit=None,
            )
        )

    print(f"\n{'=' * 80}")
    print("Parameter Study Classification Results")
    print(f"{'=' * 80}")
    for result in comparison_results:
        assert result.classification_metrics is not None
        print(f"\nParameter {result.parameter_value:.4f}:")
        print(f"  MCC: {result.classification_metrics.matthews_corrcoef:.4f}")
    print(f"{'=' * 80}\n")

    assert_regression_checks(
        comparison_results,
        context=context,
        execution_target=execution_target,
        gpu_exemption=gpu_exemption,
    )

    return bs_study, comparison_results


def run_single_point_test(
    n: int,
    expected_bs: dict[str, float],
    setup_function: SetupFunction,
    *,
    seed: int,
) -> None:
    """Run a seeded random-sampling case on CPU and compare its basin fractions.

    The setup's sampler draws ``n`` initial conditions from the CPU random stream seeded
    with ``seed``, so ``expected_bs`` holds the fractions a previous CPU run produced for
    exactly these initial conditions, and the comparison uses :func:`regression_atol`.
    CUDA generators produce a different stream for the same seed, so this runner has no
    GPU target.

    :param n: Number of initial conditions to sample.
    :param expected_bs: Expected basin stability values (label -> value).
    :param setup_function: Function that returns system properties.
    :param seed: Random seed for the sampler.
    :raises AssertionError: If validation fails.
    """
    set_seed(seed)

    props = setup_function(device="cpu")

    solver = props.get("solver")
    assert solver is not None
    solver = solver.clone(device="cpu", cache_dir=None)

    bse = BasinStabilityEstimator(
        n=n,
        ode_system=props["ode_system"],
        sampler=props["sampler"],
        solver=solver,
        feature_extractor=props.get("feature_extractor"),
        predictor=props.get("estimator"),
        template_integrator=props.get("template_integrator"),
        feature_selector=None,
    )

    basin_stability = bse.run()["basin_stability"]
    assert_predictor_used_backend(bse.predictor, "cpu")

    assert bse.y0 is not None
    assert len(bse.y0) == n, f"Expected {n} points, but got {len(bse.y0)}"

    atol = regression_atol(n)
    for label in sorted(set(expected_bs) | set(basin_stability)):
        assert_basin_stability_matches(
            basin_stability.get(label, 0.0),
            expected_bs.get(label, 0.0),
            label=label,
            context=f"seeded N={n} run",
            atol=atol,
        )
