"""Integration tests for the Duffing oscillator case study."""

import csv
import json
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from case_studies.duffing_oscillator.setup_duffing_oscillator_system import (
    setup_duffing_oscillator_system,
)
from sklearn.metrics import adjusted_rand_score
from test_support import (
    CPU_AND_GPU_WITH_CUML_TARGETS,
    ExecutionTarget,
    assert_basin_fractions_consistent,
    assert_predictor_used_backend,
    bonferroni_z_limit,
    compute_basin_fraction_comparisons,
    compute_classification_metrics,
)

from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.predictors.dbscan_clusterer import DBSCANClusterer
from pybasin.predictors.kneighbors_classifier import KNeighborsClassifier
from pybasin.predictors.tuned_clusterer import EpsilonProminenceSearch, TunedClusterer
from pybasin.samplers import CsvSampler
from pybasin.template_integrator import TemplateIntegrator
from pybasin.utils import set_seed
from tests.conftest import ArtifactCollector
from tests.integration.test_helpers import (
    UnsupervisedBasinFractionComparison,
    UnsupervisedComparisonResult,
    run_basin_stability_test,
    unsupervised_comparison,
)

MIN_UNSUPERVISED_F1 = 0.85
"""Smallest accepted per-class F1 of the DBSCAN clusters after template relabeling.

DBSCAN has no templates, so trajectories near a basin boundary can end up in the
neighbouring cluster; the floor accepts that while failing a cluster that merges or
splits attractors. The value is a judgment call, not a derived bound.
"""


def run_duffing_unsupervised(
    *, execution_target: ExecutionTarget
) -> tuple[BasinStabilityEstimator, UnsupervisedComparisonResult]:
    """Run the Duffing unsupervised DBSCAN + KNN-template-relabeling pipeline.

    :param execution_target: Device on which the solver, sampler, and predictors run.
        Every target reads the same reference coordinates so per-sample classification
        metrics compare identical initial conditions.
    :return: Tuple of (BasinStabilityEstimator, UnsupervisedComparisonResult).
    :raises AssertionError: If validation fails.
    """
    # Load expected results from the supervised reference JSON.
    json_path = Path(__file__).parent / "main_duffing_supervised.json"
    ground_truth_csv = Path(__file__).parent / "ground_truths" / "main" / "main_duffing.csv"
    with open(json_path) as f:
        meta = json.load(f)
    label_map: dict[str, str] = meta.get("label_map", {})
    expected_results = meta["data"]
    for result in expected_results:
        result["label"] = label_map.get(result["label"], result["label"])

    # Setup system - we'll use its KNN classifier and template integrator for relabeling
    set_seed(42)
    props = setup_duffing_oscillator_system(device=execution_target.value)
    knn_classifier = cast(KNeighborsClassifier, props.get("estimator"))
    template_integrator = props.get("template_integrator")
    assert isinstance(template_integrator, TemplateIntegrator)

    solver = props.get("solver")
    assert solver is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)
    sampler = CsvSampler(
        ground_truth_csv,
        coordinate_columns=["x1", "x2"],
        label_column="label",
        device=execution_target.value,
    )
    n_samples = 4000

    # Use DBSCAN clustering for unsupervised discovery
    dbscan_clusterer = TunedClusterer(estimator=DBSCANClusterer(), search=EpsilonProminenceSearch())

    bse = BasinStabilityEstimator(
        n=n_samples,
        ode_system=props["ode_system"],
        sampler=sampler,
        solver=solver,
        feature_extractor=props.get("feature_extractor"),
        predictor=dbscan_clusterer,
        feature_selector=None,
    )

    result = bse.run()
    expected_backend = "gpu" if execution_target.is_gpu else "cpu"
    assert_predictor_used_backend(bse.predictor, expected_backend)
    basin_stability = result["basin_stability"]

    # Verify we found the expected number of clusters (excluding NaN)
    expected_n_clusters = len([r for r in expected_results if r["basinStability"] > 0])
    actual_n_clusters = len([bs for bs in basin_stability.values() if bs > 0])
    assert actual_n_clusters == expected_n_clusters, (
        f"Number of clusters mismatch: expected {expected_n_clusters}, got {actual_n_clusters}"
    )

    # Relabel DBSCAN clusters by cross-referencing with KNN templates
    # For each DBSCAN cluster, find which template it best matches via majority vote
    assert bse.solution is not None
    assert bse.solution.features is not None

    features = bse.solution.features.cpu().numpy()
    dbscan_labels = np.array(bse.solution.labels)

    # Fit KNN classifier to get template-based predictions
    # First integrate templates, then fit with features from the feature extractor
    feature_extractor = props.get("feature_extractor")
    assert feature_extractor is not None
    template_integrator.integrate(solver, props["ode_system"])
    X_train, y_train = template_integrator.get_training_data(feature_extractor)
    knn_classifier.fit(X_train, y_train)
    assert_predictor_used_backend(knn_classifier, expected_backend)

    # For bounded trajectories, get KNN predictions
    bounded_mask = dbscan_labels != "NaN"
    bounded_features = features
    knn_predictions = knn_classifier.predict(bounded_features)

    # Build mapping: DBSCAN cluster → template label (majority vote)
    # Also store purity info per cluster for later merging with attractor results
    unique_dbscan_labels = np.unique(dbscan_labels[bounded_mask])
    cluster_to_template: dict[int, str] = {}
    cluster_purity_info: dict[int, dict[str, int | float]] = {}

    # Map bounded indices for KNN lookup
    bounded_indices = np.where(bounded_mask)[0]

    for cluster_label in unique_dbscan_labels:
        # Get indices of trajectories in this DBSCAN cluster
        cluster_mask = dbscan_labels == cluster_label
        cluster_indices = np.where(cluster_mask & bounded_mask)[0]

        # Get KNN predictions for trajectories in this cluster
        knn_indices = [np.where(bounded_indices == idx)[0][0] for idx in cluster_indices]
        cluster_knn_labels = knn_predictions[knn_indices]

        # Majority vote determines which template this cluster matches
        unique_templates, counts = np.unique(cluster_knn_labels, return_counts=True)
        majority_idx = np.argmax(counts)
        majority_template = unique_templates[majority_idx]
        majority_count = int(counts[majority_idx])
        total_count = len(cluster_knn_labels)

        # Store with integer key (cluster_label is np.int64)
        cluster_to_template[int(cluster_label)] = str(majority_template)
        cluster_purity_info[int(cluster_label)] = {
            "cluster_size": total_count,
            "majority_count": majority_count,
            "purity": majority_count / total_count if total_count > 0 else 0.0,
        }

    # Build reverse mapping: template label → DBSCAN cluster
    template_to_cluster: dict[str, int] = {v: k for k, v in cluster_to_template.items()}

    # Compute overall agreement: % of bounded trajectories where DBSCAN matches KNN
    dbscan_relabeled_bounded = np.array([
        cluster_to_template[int(lbl)] for lbl in dbscan_labels[bounded_mask]
    ])
    agreement_count = np.sum(dbscan_relabeled_bounded == knn_predictions)
    overall_agreement = float(agreement_count / len(knn_predictions))

    # Compute Adjusted Rand Index comparing DBSCAN clusters to KNN predictions
    # Convert string labels to integers for ARI computation
    dbscan_bounded = dbscan_labels[bounded_mask]
    ari = adjusted_rand_score(dbscan_bounded, knn_predictions)

    # Relabel all trajectories using the cluster-to-template mapping
    # Note: dbscan_labels contains integers (np.int64)
    relabeled: np.ndarray = np.empty(len(dbscan_labels), dtype=object)
    for i, lbl in enumerate(dbscan_labels):
        relabeled[i] = cluster_to_template.get(int(lbl), "NaN")

    # Update solution labels for artifact generation
    bse.solution.set_labels(relabeled)

    # Load the stored labels for the same initial conditions
    ground_truth_labels_raw: list[str] = []
    with open(ground_truth_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label_value = row.get("label")
            if label_value is None:
                raise ValueError("Ground truth CSV must have a 'label' column")
            ground_truth_labels_raw.append(label_value)
    ground_truth_labels: np.ndarray = np.array([
        label_map.get(str(lbl), str(lbl)) for lbl in ground_truth_labels_raw
    ])
    relabeled_strings = np.array([str(label) for label in relabeled])

    metrics = compute_classification_metrics(ground_truth_labels, relabeled_strings)
    context = f"duffing unsupervised ({execution_target.value})"
    attractor_comparisons: list[UnsupervisedBasinFractionComparison] = []
    for basin in compute_basin_fraction_comparisons(ground_truth_labels, relabeled_strings):
        if basin.label == "NaN":
            continue
        dbscan_cluster = template_to_cluster.get(basin.label, -1)
        purity_info = cluster_purity_info.get(dbscan_cluster, {})
        attractor_comparisons.append(
            unsupervised_comparison(
                basin,
                dbscan_label=str(dbscan_cluster),
                cluster_size=int(purity_info.get("cluster_size", 0)),
                majority_count=int(purity_info.get("majority_count", 0)),
                purity=float(purity_info.get("purity", 0.0)),
            )
        )
        f1_for_class = metrics.f1_per_class.get(basin.label, 0.0)
        assert f1_for_class >= MIN_UNSUPERVISED_F1, (
            f"Label '{basin.label}': F1-score {f1_for_class:.4f} is below "
            f"{MIN_UNSUPERVISED_F1} for {context}"
        )
    assert_basin_fractions_consistent(attractor_comparisons, context=context)

    comparison = UnsupervisedComparisonResult(
        system_name="duffing",
        case_name="case2",
        overall_agreement=overall_agreement,
        adjusted_rand_index=float(ari),
        n_clusters_found=actual_n_clusters,
        n_clusters_expected=expected_n_clusters,
        attractors=attractor_comparisons,
        uncertainty_sigma_limit=bonferroni_z_limit(len(attractor_comparisons)),
        classification_metrics=metrics,
    )

    return bse, comparison


@pytest.mark.parametrize("execution_target", CPU_AND_GPU_WITH_CUML_TARGETS)
class TestDuffing:
    """Integration tests for Duffing oscillator basin stability estimation."""

    @pytest.mark.integration
    def test_baseline_supervised(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Test Duffing oscillator baseline with supervised classification approach.

        Parameters: δ=0.08, k3=1, A=0.2
        Expected attractors: y1-y5 (various n-cycles)
        Uses supervised KNN classification with known attractor templates.

        Verifies:
        1. Number of ICs used matches the stored reference count
        2. Classification metrics: MCC of at least ``MIN_MCC``
        """
        json_path = Path(__file__).parent / "main_duffing_supervised.json"
        ground_truth_csv = Path(__file__).parent / "ground_truths" / "main" / "main_duffing.csv"
        bse, comparison = run_basin_stability_test(
            json_path,
            setup_duffing_oscillator_system,
            n=4000,
            seed=42,
            ground_truth_csv=ground_truth_csv,
            coordinate_columns=["x1", "x2"],
            execution_target=execution_target,
        )

        if artifact_collector is not None:
            artifact_collector.add_single_point(
                bse,
                comparison,
                trajectory_state=0,
                trajectory_x_limits=(0, 50),
                trajectory_y_limits=(-1.4, 1.4),
                trajectory_y_ticks=[-1, 1],
                phase_space_axes=(0, 1),
                gpu=execution_target.is_gpu,
            )

    @pytest.mark.integration
    def test_baseline_unsupervised(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Test Duffing oscillator baseline with unsupervised clustering approach.

        Parameters: δ=0.08, k3=1, A=0.2
        Uses unsupervised clustering (DBSCAN) to discover attractors, then
        cross-references with supervised templates to assign meaningful labels.

        This demonstrates:
        1. DBSCAN discovers the correct number of clusters
        2. Relabeling via KNN templates assigns correct attractor names
        3. Basin stability values match the supervised reference
        """
        bse, comparison = run_duffing_unsupervised(execution_target=execution_target)

        if artifact_collector is not None:
            artifact_collector.add_unsupervised(
                bse,
                comparison,
                trajectory_state=0,
                trajectory_x_limits=(0, 50),
                trajectory_y_limits=(-1.4, 1.4),
                trajectory_y_ticks=[-1, 1],
                phase_space_axes=(0, 1),
                gpu=execution_target.is_gpu,
            )
