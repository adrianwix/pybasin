"""Execution-target configuration for root accuracy drivers."""

import json
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import pytest
from test_support import ExecutionTarget

from pybasin.protocols import SolverProtocol
from pybasin.template_integrator import TemplateIntegrator
from tests.integration.duffing import test_duffing
from tests.integration.rossler_network import test_rossler_network
from tests.integration.test_helpers import (
    run_basin_stability_test,
    run_parameter_study_test,
    run_single_point_test,
)


class SolverConfiguredError(Exception):
    pass


@pytest.mark.parametrize("execution_target", [ExecutionTarget.CPU, ExecutionTarget.GPU])
@pytest.mark.parametrize("runner", ["single", "study"])
def test_accuracy_drivers_request_uncached_integration(
    tmp_path: Path,
    execution_target: ExecutionTarget,
    runner: Literal["single", "study"],
) -> None:
    solver = Mock(spec=SolverProtocol)
    solver.clone.side_effect = SolverConfiguredError
    setup = Mock(
        return_value={
            "solver": solver,
            "feature_extractor": Mock(),
            "estimator": Mock(),
        }
    )
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"data": [{"parameter": 0.0, "bs_x": 1.0}]}))

    with pytest.raises(SolverConfiguredError):
        if runner == "single":
            run_basin_stability_test(
                reference,
                setup,
                n=1,
                ground_truth_csv=tmp_path / "labels.csv",
                coordinate_columns=["x"],
                execution_target=execution_target,
            )
        else:
            run_parameter_study_test(
                reference,
                setup,
                "n",
                ground_truths_dir=tmp_path,
                coordinate_columns=["x"],
                execution_target=execution_target,
            )

    solver.clone.assert_called_once_with(device=execution_target.value, cache_dir=None)


def test_seeded_single_point_driver_integrates_uncached_on_cpu() -> None:
    solver = Mock(spec=SolverProtocol)
    solver.clone.side_effect = SolverConfiguredError
    setup = Mock(return_value={"solver": solver})

    with pytest.raises(SolverConfiguredError):
        run_single_point_test(1, {"x": 1.0}, setup, seed=0)

    setup.assert_called_once_with(device="cpu")
    solver.clone.assert_called_once_with(device="cpu", cache_dir=None)


@pytest.mark.parametrize("execution_target", [ExecutionTarget.CPU, ExecutionTarget.GPU])
@pytest.mark.parametrize("runner", ["baseline", "sweep"])
def test_rossler_drivers_request_uncached_integration(
    monkeypatch: pytest.MonkeyPatch,
    execution_target: ExecutionTarget,
    runner: Literal["baseline", "sweep"],
) -> None:
    solver = Mock(spec=SolverProtocol)
    solver.clone.side_effect = SolverConfiguredError
    sampler = Mock(n_samples=1)
    setup = Mock(
        return_value={
            "solver": solver,
            "sampler": sampler,
            "n": 1,
            "feature_extractor": Mock(),
            "estimator": Mock(),
        }
    )
    monkeypatch.setattr(test_rossler_network, "setup_rossler_network_system", setup)
    monkeypatch.setattr(test_rossler_network, "shared_sampler", Mock(return_value=sampler))

    with pytest.raises(SolverConfiguredError):
        if runner == "baseline":
            test_rossler_network.run_rossler_baseline(None, execution_target=execution_target)
        else:
            test_rossler_network.run_rossler_k_sweep(None, execution_target=execution_target)

    setup.assert_called_once_with(device=execution_target.value)
    solver.clone.assert_called_once_with(device=execution_target.value, cache_dir=None)


@pytest.mark.parametrize("execution_target", [ExecutionTarget.CPU, ExecutionTarget.GPU])
def test_duffing_unsupervised_requests_uncached_integration(
    monkeypatch: pytest.MonkeyPatch, execution_target: ExecutionTarget
) -> None:
    solver = Mock(spec=SolverProtocol)
    solver.clone.side_effect = SolverConfiguredError
    setup = Mock(
        return_value={
            "solver": solver,
            "estimator": Mock(),
            "template_integrator": Mock(spec=TemplateIntegrator),
        }
    )
    monkeypatch.setattr(test_duffing, "setup_duffing_oscillator_system", setup)
    monkeypatch.setattr(test_duffing, "set_seed", Mock())

    with pytest.raises(SolverConfiguredError):
        test_duffing.run_duffing_unsupervised(execution_target=execution_target)

    setup.assert_called_once_with(device=execution_target.value)
    solver.clone.assert_called_once_with(device=execution_target.value, cache_dir=None)
