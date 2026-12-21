"""Integration tests for the Rössler network case study.

The CPU and GPU parameters integrate the same 500 stored initial conditions, at the
baseline coupling strength and at the 11 coupling strengths of Menck et al. (2013), and
compare the labels with the stored pybasin labels for those initial conditions using the
same checks as the other root regression tests. The artifacts also record pybasin's
fractions next to the values Menck et al. (2013) report for the same network. That
comparison is an example of reproducing a published curve and is not asserted: the
paper's initial conditions and per-trajectory results are not available.

The GPU rerun of the coupling-strength sweep is recorded and not asserted
(``K_SWEEP_GPU_EXEMPTION``). The case is an example use case, not a validation, and
near the edges of the synchronization window this chaotic network's GPU labels do not
reproduce, not even between two GPU runs on the same RTX 2080 Ti: one run differed from
the stored labels at K=0.119 with MCC 0.71, the next at K=0.119 by 1.8 percentage points
of the desynchronized fraction, a third moved 52, 26, 4 and 53 labels at K=0.119,
0.139, 0.159 and 0.317, and a fourth moved 48, 24, 6, 1 and 60 labels at K=0.119, 0.139,
0.159, 0.179 and 0.317. The baseline point, K=0.218, reproduces the stored labels on the
GPU and meets the same checks as on the CPU.
"""

from pathlib import Path

import numpy as np
import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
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
from pybasin.samplers import CsvSampler
from pybasin.study_params import SweepStudyParams
from tests.conftest import ArtifactCollector
from tests.integration.rossler_network.generate_initial_conditions import COORDINATE_COLUMNS
from tests.integration.test_helpers import (
    ComparisonResult,
    GpuExemption,
    PublishedValueComparison,
    assert_regression_checks,
    compare_with_stored_labels,
)

GROUND_TRUTHS_DIR = Path(__file__).parent / "ground_truths"
INITIAL_CONDITIONS_CSV = GROUND_TRUTHS_DIR / "initial_conditions.csv"
REFERENCE_LABELS_CSV = GROUND_TRUTHS_DIR / "reference_labels.csv"
ROSSLER_LABELS = {"synchronized", "desynchronized", "unbounded"}
REFERENCE_NAME = "Menck et al. (2013)"
K_SWEEP_GPU_EXEMPTION = GpuExemption(
    parameter_values=tuple(float(coupling) for coupling in MENCK_K_VALUES),
    reason=(
        "Example use case, not a validation: near the edges of the synchronization window "
        "the network's GPU labels differ even between two GPU runs."
    ),
)
"""Every point of the coupling-strength sweep; see the module docstring."""


def reference_label_column(coupling: float) -> str:
    """Column of ``REFERENCE_LABELS_CSV`` holding the stored labels for ``coupling``."""
    return f"K={coupling:.3f}"


def shared_sampler(execution_target: ExecutionTarget) -> CsvSampler:
    """Load the initial-condition rows shared by the CPU and GPU runs."""
    return CsvSampler(
        INITIAL_CONDITIONS_CSV,
        coordinate_columns=COORDINATE_COLUMNS,
        device=execution_target.value,
    )


def _stored_labels(coupling: float) -> np.ndarray:
    stored = pd.read_csv(REFERENCE_LABELS_CSV, dtype=str)  # type: ignore[reportUnknownMemberType]
    return stored[reference_label_column(coupling)].to_numpy(dtype=str)  # type: ignore[reportUnknownMemberType]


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


def run_rossler_baseline(
    artifact_collector: ArtifactCollector | None, *, execution_target: ExecutionTarget
) -> None:
    """Rerun the baseline coupling strength on the stored initial conditions.

    :param execution_target: Device for integration and feature extraction.
    """
    published_sb = float(MENCK_SB[np.isclose(MENCK_K_VALUES, BASELINE_K)][0])
    context = f"rossler_network baseline ({execution_target.value})"

    props = setup_rossler_network_system(device=execution_target.value)
    sampler = shared_sampler(execution_target)
    assert sampler.n_samples == props["n"]
    solver = props.get("solver")
    assert solver is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)

    bse = BasinStabilityEstimator(
        n=props["n"],
        ode_system=props["ode_system"],
        sampler=sampler,
        solver=solver,
        feature_extractor=props.get("feature_extractor"),
        predictor=props.get("estimator"),
        template_integrator=props.get("template_integrator"),
        feature_selector=None,
    )
    bse.run()
    assert bse.solution is not None and bse.solution.labels is not None
    assert solver.device.type == execution_target.value

    labels = np.array([str(label) for label in bse.solution.labels])
    metrics, comparisons = compare_with_stored_labels(_stored_labels(BASELINE_K), labels)
    comparison_result = ComparisonResult(
        system_name="rossler_network",
        case_name="baseline",
        attractors=comparisons,
        uncertainty_sigma_limit=None,
        parameter_value=BASELINE_K,
        classification_metrics=metrics,
        published=_published_comparisons(labels, published_sb),
        published_reference_name=REFERENCE_NAME,
    )
    assert_regression_checks(
        [comparison_result], context=context, execution_target=execution_target
    )
    if artifact_collector is not None:
        artifact_collector.add_single_point(bse, comparison_result, gpu=execution_target.is_gpu)


def rossler_k_sweep(
    execution_target: ExecutionTarget,
) -> tuple[BasinStabilityStudy, list[np.ndarray]]:
    """Run the coupling-strength sweep on the stored initial conditions.

    :param execution_target: Device for integration and feature extraction.
    :return: The study and the labels at each value of ``MENCK_K_VALUES``.
    """
    props = setup_rossler_network_system(device=execution_target.value)
    sampler = shared_sampler(execution_target)
    assert sampler.n_samples == props["n"]

    study_params = SweepStudyParams(
        **{'ode_system.params["K"]': MENCK_K_VALUES.tolist()},
    )

    solver = props.get("solver")
    feature_extractor = props.get("feature_extractor")
    estimator = props.get("estimator")
    template_integrator = props.get("template_integrator")
    assert solver is not None
    solver = solver.clone(device=execution_target.value, cache_dir=None)
    assert solver.device.type == execution_target.value
    assert feature_extractor is not None
    assert estimator is not None

    bs_study = BasinStabilityStudy(
        n=props["n"],
        ode_system=props["ode_system"],
        sampler=sampler,
        solver=solver,
        feature_extractor=feature_extractor,
        estimator=estimator,
        study_params=study_params,
        template_integrator=template_integrator,
    )
    bs_study.run()

    sweep_labels: list[np.ndarray] = []
    for result in bs_study.results:
        result_labels = result["labels"]
        assert result_labels is not None
        sweep_labels.append(np.array([str(label) for label in result_labels]))
    return bs_study, sweep_labels


def run_rossler_k_sweep(
    artifact_collector: ArtifactCollector | None, *, execution_target: ExecutionTarget
) -> None:
    """Rerun the coupling-strength sweep and compare every point with the stored labels.

    :param execution_target: Device for integration and feature extraction.
    """
    context = f"rossler_network k_sweep ({execution_target.value})"
    bs_study, sweep_labels = rossler_k_sweep(execution_target)

    comparison_results: list[ComparisonResult] = []
    for labels, coupling, published_sb in zip(sweep_labels, MENCK_K_VALUES, MENCK_SB, strict=True):
        metrics, comparisons = compare_with_stored_labels(_stored_labels(float(coupling)), labels)
        comparison_results.append(
            ComparisonResult(
                system_name="rossler_network",
                case_name="k_sweep",
                attractors=comparisons,
                uncertainty_sigma_limit=None,
                parameter_value=float(coupling),
                classification_metrics=metrics,
                published=_published_comparisons(labels, float(published_sb)),
                published_reference_name=REFERENCE_NAME,
            )
        )
    assert_regression_checks(
        comparison_results,
        context=context,
        execution_target=execution_target,
        gpu_exemption=K_SWEEP_GPU_EXEMPTION,
    )

    if artifact_collector is not None:
        artifact_collector.add_parameter_sweep(
            bs_study, comparison_results, parameter_name="K", gpu=execution_target.is_gpu
        )


@pytest.mark.parametrize("execution_target", CPU_AND_GPU_TARGETS)
class TestRosslerNetwork:
    """Regression tests for the Rössler network case study."""

    @pytest.mark.integration
    def test_baseline(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Rerun the baseline coupling strength ``BASELINE_K`` on the stored initial conditions.

        The baseline is also a point of the sweep; this test produces the single-point
        artifacts (basin stability, state space and feature space plots).
        """
        run_rossler_baseline(artifact_collector, execution_target=execution_target)

    @pytest.mark.integration
    def test_parameter_k(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Rerun the 11 coupling strengths of Menck et al. (2013) on the stored initial conditions.

        The GPU rerun is recorded and not asserted (``K_SWEEP_GPU_EXEMPTION``).
        """
        run_rossler_k_sweep(artifact_collector, execution_target=execution_target)
