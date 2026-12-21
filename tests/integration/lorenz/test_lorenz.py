"""Integration tests for the Lorenz system case study."""

from pathlib import Path

import pytest
from case_studies.lorenz.setup_lorenz_system import setup_lorenz_system
from test_support import CPU_AND_GPU_WITH_CUML_TARGETS, ExecutionTarget

from tests.conftest import ArtifactCollector
from tests.integration.test_helpers import (
    GpuExemption,
    run_basin_stability_test,
    run_parameter_study_test,
    run_single_point_test,
)


@pytest.mark.parametrize("execution_target", CPU_AND_GPU_WITH_CUML_TARGETS)
class TestLorenz:
    """Integration tests for Lorenz system basin stability estimation."""

    @pytest.mark.integration
    def test_baseline(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Test Lorenz system case 1 - broken butterfly attractor parameters.

        Parameters: sigma=0.12, r=0.0, b=-0.6
        Expected attractors: chaotic attractor 1, chaotic attractor 2, unbounded

        Verifies:
        1. Number of ICs used matches the stored reference count
        2. Classification metrics: MCC of at least ``MIN_MCC``
        """
        json_path = Path(__file__).parent / "main_lorenz.json"
        ground_truth_csv = Path(__file__).parent / "ground_truths" / "main" / "main_lorenz.csv"
        bse, comparison = run_basin_stability_test(
            json_path,
            setup_lorenz_system,
            n=4000,
            seed=42,
            ground_truth_csv=ground_truth_csv,
            coordinate_columns=["x1", "x2", "x3"],
            execution_target=execution_target,
        )

        if artifact_collector is not None:
            artifact_collector.add_single_point(
                bse,
                comparison,
                phase_space_axes=(0, 2),
                hidden_state_space_labels=["unbounded"],
                hidden_phase_space_labels=["unbounded"],
                gpu=execution_target.is_gpu,
            )

    @pytest.mark.integration
    def test_parameter_sigma(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Test Lorenz sigma parameter sweep using classification metrics.

        Studies the effect of varying sigma parameter from 0.12 to 0.18 on basin stability.

        Verifies:
        1. Parameter sweep over sigma
        2. Classification metrics: MCC of at least ``MIN_MCC`` for each parameter point
        """
        json_path = Path(__file__).parent / "main_lorenz_sigma_study.json"
        ground_truths_dir = Path(__file__).parent / "ground_truths" / "sigmaStudy"
        bs_study, comparisons = run_parameter_study_test(
            json_path,
            setup_lorenz_system,
            parameter_name='ode_system.params["sigma"]',
            n=2000,
            seed=42,
            ground_truths_dir=ground_truths_dir,
            coordinate_columns=["x1", "x2", "x3"],
            compute_orbit_data=artifact_collector is not None,
            execution_target=execution_target,
        )

        if artifact_collector is not None:
            artifact_collector.add_parameter_sweep(
                bs_study, comparisons, parameter_name="sigma", gpu=execution_target.is_gpu
            )

    @pytest.mark.integration
    def test_hyperparameter_n(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Test hyperparameter n - convergence study varying sample size N.

        Verifies:
        1. Parameter sweep over N (sample size)
        2. Classification metrics: MCC of at least ``MIN_MCC`` for each parameter point
        """
        json_path = Path(__file__).parent / "main_lorenz_hyperparameters.json"
        ground_truths_dir = Path(__file__).parent / "ground_truths" / "hyperpN"
        bs_study, comparisons = run_parameter_study_test(
            json_path,
            setup_lorenz_system,
            parameter_name="n",
            seed=42,
            ground_truths_dir=ground_truths_dir,
            coordinate_columns=["x1", "x2", "x3"],
            compute_orbit_data=artifact_collector is not None,
            execution_target=execution_target,
        )

        if artifact_collector is not None:
            artifact_collector.add_parameter_sweep(
                bs_study, comparisons, parameter_name="n", gpu=execution_target.is_gpu
            )

    @pytest.mark.integration
    def test_hyperparameter_rtol(
        self,
        artifact_collector: ArtifactCollector | None,
        execution_target: ExecutionTarget,
    ) -> None:
        """Relative-tolerance study from rtol=1e-3 to 1e-8 on the stored initial conditions.

        The study reproduces the tolerance study of the bSTAB paper (Stender & Hoffmann,
        Nonlinear Dynamics 107, 1451-1468, 2022, doi:10.1007/s11071-021-06786-5), which
        loosens the integration tolerance on purpose to show how attractor detection
        degrades. At the loosest point, rtol=1e-3, the integration error rather than the
        initial condition decides which attractor a trajectory reaches: the stored CPU
        fractions there (chaotic attractor 1, chaotic attractor 2, unbounded) are 0.0285,
        0.023 and 0.9485, against 0.0785-0.085,
        0.0815-0.098 and 0.82-0.8335 for rtol <= 1e-5. A GPU rerun rounds differently and
        moves labels at that point (129 of 2000 on an RTX 2080 Ti, MCC 0.31), so the GPU
        rerun of rtol=1e-3 is recorded and not asserted. Every other point meets the same
        checks on CPU and GPU.
        """
        json_path = Path(__file__).parent / "main_lorenz_hyperpTol.json"
        ground_truths_dir = Path(__file__).parent / "ground_truths" / "hyperpTol"
        bs_study, comparisons = run_parameter_study_test(
            json_path,
            setup_lorenz_system,
            parameter_name="solver.rtol",
            n=2000,
            seed=42,
            ground_truths_dir=ground_truths_dir,
            coordinate_columns=["x1", "x2", "x3"],
            compute_orbit_data=artifact_collector is not None,
            execution_target=execution_target,
            gpu_exemption=GpuExemption(
                parameter_values=(1e-3,),
                reason=(
                    "Loosest point of the tolerance study (Stender & Hoffmann 2022): the "
                    "integration error decides the attractor, so GPU rounding moves labels."
                ),
            ),
        )

        if artifact_collector is not None:
            artifact_collector.add_parameter_sweep(
                bs_study,
                comparisons,
                parameter_name="rtol",
                interval="log",
                gpu=execution_target.is_gpu,
            )


@pytest.mark.integration
@pytest.mark.no_artifacts
def test_n200() -> None:
    """Seeded random-sampling run with N=200 on CPU (seed=42).

    The expected fractions are those of the 200 initial conditions the CPU random stream
    draws for seed 42.
    """
    run_single_point_test(
        n=200,
        expected_bs={
            "chaotic attractor 1": 0.05,
            "chaotic attractor 2": 0.085,
            "unbounded": 0.865,
        },
        setup_function=setup_lorenz_system,
        seed=42,
    )
