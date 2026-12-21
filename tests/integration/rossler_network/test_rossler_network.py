"""Integration tests for the Rössler network example.

The case has no stored per-trajectory reference. The tests run the baseline and the
coupling-strength sweep on the requested execution target, check that every trajectory
receives one of the case's labels, and record pybasin's fractions next to the basin
stability that Menck et al. (2013) report for the same network. That comparison is an
example of reproducing a published curve and is not asserted: the paper's initial
conditions and per-trajectory results are not available.
"""

import numpy as np
import pytest
from case_studies.rossler_network.setup_rossler_network_system import (
    BASELINE_K,
    MENCK_K_VALUES,
    MENCK_SB,
    setup_rossler_network_system,
)
from test_support import CPU_AND_GPU_TARGETS, ExecutionTarget

from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.basin_stability_study import BasinStabilityStudy
from pybasin.study_params import SweepStudyParams
from tests.conftest import ArtifactCollector
from tests.integration.test_helpers import ComparisonResult, PublishedValueComparison

ROSSLER_LABELS = {"synchronized", "desynchronized", "unbounded"}
REFERENCE_NAME = "Menck et al. (2013)"


def _published_comparisons(
    labels: np.ndarray, published_sb: float
) -> list[PublishedValueComparison]:
    """pybasin's synchronized and bounded fractions next to the published value.

    Menck et al. report the basin stability of the synchronous state. pybasin also
    separates bounded trajectories that do not synchronize, so both the synchronized
    fraction and the bounded fraction (synchronized plus desynchronized) are recorded.
    """
    label_set = set(labels.tolist())
    assert label_set <= ROSSLER_LABELS, f"Unexpected labels {label_set - ROSSLER_LABELS}"
    sample_count = len(labels)
    synchronized = int(np.count_nonzero(labels == "synchronized"))
    desynchronized = int(np.count_nonzero(labels == "desynchronized"))
    return [
        PublishedValueComparison(
            quantity="synchronized",
            sample_count=sample_count,
            actual_count=synchronized,
            published_bs=published_sb,
        ),
        PublishedValueComparison(
            quantity="synchronized + desynchronized",
            sample_count=sample_count,
            actual_count=synchronized + desynchronized,
            published_bs=published_sb,
        ),
    ]


def _print_published_comparisons(
    coupling: float, comparisons: list[PublishedValueComparison]
) -> None:
    for comparison in comparisons:
        print(
            f"K={coupling:.3f} {comparison.quantity:>30}: pybasin {comparison.actual_bs:.3f} "
            f"± {comparison.actual_e_abs:.3f}, {REFERENCE_NAME} {comparison.published_bs:.3f}"
        )


def run_rossler_baseline(
    artifact_collector: ArtifactCollector | None, *, execution_target: ExecutionTarget
) -> None:
    """Run the Rössler network baseline and record it next to the published value.

    :param execution_target: Device for sampling, integration, and feature extraction.
    """
    published_sb = float(MENCK_SB[np.isclose(MENCK_K_VALUES, BASELINE_K)][0])

    props = setup_rossler_network_system(device=execution_target.value)
    solver = props.get("solver")
    assert solver is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)

    bse = BasinStabilityEstimator(
        n=props["n"],
        ode_system=props["ode_system"],
        sampler=props["sampler"],
        solver=solver,
        feature_extractor=props.get("feature_extractor"),
        predictor=props.get("estimator"),
        template_integrator=props.get("template_integrator"),
        feature_selector=None,
    )
    bse.run()

    assert bse.solution is not None and bse.solution.labels is not None
    labels = np.array([str(label) for label in bse.solution.labels])
    published = _published_comparisons(labels, published_sb)
    _print_published_comparisons(BASELINE_K, published)

    comparison_result = ComparisonResult(
        system_name="rossler_network",
        case_name="baseline",
        attractors=[],
        uncertainty_sigma_limit=None,
        parameter_value=BASELINE_K,
        published=published,
        published_reference_name=REFERENCE_NAME,
    )
    if artifact_collector is not None:
        artifact_collector.add_single_point(bse, comparison_result, gpu=execution_target.is_gpu)


def run_rossler_k_sweep(
    artifact_collector: ArtifactCollector | None, *, execution_target: ExecutionTarget
) -> None:
    """Run the Rössler network K-sweep and record it next to the published curve.

    :param execution_target: Device for sampling, integration, and feature extraction.
    """
    props = setup_rossler_network_system(device=execution_target.value)

    study_params = SweepStudyParams(
        **{'ode_system.params["K"]': MENCK_K_VALUES.tolist()},
    )

    solver = props.get("solver")
    feature_extractor = props.get("feature_extractor")
    estimator = props.get("estimator")
    template_integrator = props.get("template_integrator")
    assert solver is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)
    assert feature_extractor is not None
    assert estimator is not None

    bs_study = BasinStabilityStudy(
        n=props["n"],
        ode_system=props["ode_system"],
        sampler=props["sampler"],
        solver=solver,
        feature_extractor=feature_extractor,
        estimator=estimator,
        study_params=study_params,
        template_integrator=template_integrator,
    )
    bs_study.run()

    comparison_results: list[ComparisonResult] = []
    for result, coupling, published_sb in zip(
        bs_study.results, MENCK_K_VALUES, MENCK_SB, strict=True
    ):
        result_labels = result["labels"]
        assert result_labels is not None
        labels = np.array([str(label) for label in result_labels])
        published = _published_comparisons(labels, float(published_sb))
        _print_published_comparisons(float(coupling), published)
        comparison_results.append(
            ComparisonResult(
                system_name="rossler_network",
                case_name="k_sweep",
                attractors=[],
                uncertainty_sigma_limit=None,
                parameter_value=float(coupling),
                published=published,
                published_reference_name=REFERENCE_NAME,
            )
        )

    if artifact_collector is not None:
        artifact_collector.add_parameter_sweep(
            bs_study, comparison_results, parameter_name="K", gpu=execution_target.is_gpu
        )


@pytest.mark.parametrize("execution_target", CPU_AND_GPU_TARGETS)
class TestRosslerNetwork:
    """Integration tests for the Rössler network example."""

    @pytest.mark.integration
    def test_baseline(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Run the baseline coupling strength ``BASELINE_K`` and record its fractions."""
        run_rossler_baseline(artifact_collector, execution_target=execution_target)

    @pytest.mark.integration
    def test_parameter_k(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Run the 11 coupling strengths of Menck et al. (2013) and record their fractions."""
        run_rossler_k_sweep(artifact_collector, execution_target=execution_target)
