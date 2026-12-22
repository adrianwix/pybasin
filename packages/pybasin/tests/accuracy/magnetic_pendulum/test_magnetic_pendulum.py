"""Accuracy tests for the magnetic pendulum case study.

Compares `HistogramClusterer` and `PairwiseComparisonClusterer` with Attractors.jl's
labels (see `generate_ground_truth.jl`) through pybasin's full pipeline: sampling,
integrating the ODE, feature extraction, and grouping. Attractors.jl integrates with
Vern9 in float64; pybasin integrates with dopri5 in float32, the dtype `CsvSampler` reads
the initial conditions in. The basin boundaries are fractal-like, so an initial
condition close to one can settle on a different magnet under the two integrations.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from case_studies.magnetic_pendulum.setup_magnetic_pendulum_system import (
    HISTOGRAM_BIN_EDGES_X,
    HISTOGRAM_BIN_EDGES_Y,
    PAIRWISE_THRESHOLD,
    setup_magnetic_pendulum_system,
)
from sklearn.base import BaseEstimator
from test_support import (
    CPU_AND_GPU_TARGETS,
    ExecutionTarget,
    compute_basin_fraction_comparisons,
    compute_classification_metrics,
    julia_labels_to_pybasin,
)

from accuracy.acceptance import assert_labels_match_reference
from accuracy.artifacts import AccuracyArtifactCollector, AccuracyComparison
from accuracy.label_matching import match_labels_to_reference
from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.predictors import HistogramClusterer, PairwiseComparisonClusterer
from pybasin.samplers import CsvSampler

GROUND_TRUTH_DIR = Path(__file__).parent / "ground_truths"
GROUND_TRUTH_CSV = GROUND_TRUTH_DIR / "magnetic_pendulum.csv"
PROVENANCE_JSON = GROUND_TRUTH_DIR / "magnetic_pendulum_provenance.json"


def run_magnetic_pendulum_accuracy_test(
    predictor: BaseEstimator,
    label_column: str,
    method_name: str,
    *,
    execution_target: ExecutionTarget,
    match_label_numbers: bool,
) -> AccuracyComparison:
    """Run pybasin's full magnetic pendulum pipeline over the ground-truth initial conditions.

    :param predictor: Grouper to compare (``HistogramClusterer`` or
        ``PairwiseComparisonClusterer``).
    :param label_column: Which grouper's ground-truth column to compare against
        (``"label_histogram"`` or ``"label_pairwise"``).
    :param method_name: Stable method identifier used in documentation artifacts.
    :param execution_target: Device used by the sampler, solver, and grouper.
    :param match_label_numbers: Renumber the predicted labels onto the reference labels
        before scoring. Used for pairwise grouping, whose label numbers follow the order
        groups are found in; histogram labels are bin indices and are compared as they are.
    :return: Complete comparison against Attractors.jl.
    """
    device = execution_target.value
    setup = setup_magnetic_pendulum_system(device=device)

    sampler = CsvSampler(
        GROUND_TRUTH_CSV,
        coordinate_columns=["x", "y", "vx", "vy"],
        label_column=label_column,
        device=device,
    )
    solver = setup.get("solver")
    assert solver is not None
    solver = solver.clone(device=device, cache_dir=None)

    bse = BasinStabilityEstimator(
        n=sampler.n_samples,
        ode_system=setup["ode_system"],
        sampler=sampler,
        solver=solver,
        feature_extractor=setup.get("feature_extractor"),
        predictor=predictor,
        feature_selector=None,
    )
    bse.run()

    assert sampler.labels is not None
    assert bse.solution is not None and bse.solution.labels is not None

    y_true = np.array([str(int(label)) for label in julia_labels_to_pybasin(sampler.labels)])
    y_pred = np.array([str(int(label)) for label in bse.solution.labels])
    if match_label_numbers:
        y_pred = match_labels_to_reference(y_true, y_pred)
    return AccuracyComparison(
        system_name="magnetic_pendulum",
        method_name=method_name,
        execution_target=execution_target,
        classification_metrics=compute_classification_metrics(y_true, y_pred),
        basins=compute_basin_fraction_comparisons(y_true, y_pred),
    )


def test_reference_labels_come_from_attractors_jl_1_38_4() -> None:
    provenance = json.loads(PROVENANCE_JSON.read_text())

    assert provenance["generated_with"]["packages"]["Attractors"] == "1.38.4"
    assert provenance["bin_edges_x"] == HISTOGRAM_BIN_EDGES_X
    assert provenance["bin_edges_y"] == HISTOGRAM_BIN_EDGES_Y
    assert provenance["pairwise_threshold"] == PAIRWISE_THRESHOLD


@pytest.mark.parametrize("execution_target", CPU_AND_GPU_TARGETS)
def test_histogram_labels_match_attractors_jl(
    execution_target: ExecutionTarget,
    accuracy_artifact_collector: AccuracyArtifactCollector | None,
) -> None:
    predictor = HistogramClusterer(bin_edges=[HISTOGRAM_BIN_EDGES_X, HISTOGRAM_BIN_EDGES_Y])
    comparison = run_magnetic_pendulum_accuracy_test(
        predictor,
        "label_histogram",
        "histogram",
        execution_target=execution_target,
        match_label_numbers=False,
    )

    assert_labels_match_reference(comparison.classification_metrics)
    if accuracy_artifact_collector is not None:
        accuracy_artifact_collector.add(comparison)


@pytest.mark.parametrize("execution_target", CPU_AND_GPU_TARGETS)
def test_pairwise_groups_match_attractors_jl(
    execution_target: ExecutionTarget,
    accuracy_artifact_collector: AccuracyArtifactCollector | None,
) -> None:
    predictor = PairwiseComparisonClusterer(threshold=PAIRWISE_THRESHOLD, rescale_features=False)
    comparison = run_magnetic_pendulum_accuracy_test(
        predictor,
        "label_pairwise",
        "pairwise",
        execution_target=execution_target,
        match_label_numbers=True,
    )

    assert_labels_match_reference(comparison.classification_metrics)
    if accuracy_artifact_collector is not None:
        accuracy_artifact_collector.add(comparison)
