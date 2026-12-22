"""Acceptance checks shared by the root regression tests."""

import re

import numpy as np
import pytest
from test_support import ExecutionTarget, bonferroni_z_limit

from tests.integration.test_helpers import (
    MIN_MCC,
    ComparisonResult,
    GpuExemption,
    assert_regression_checks,
    compare_with_stored_labels,
)

TARGETS = [ExecutionTarget.CPU, ExecutionTarget.GPU]


def _result(stored: list[str], rerun: list[str], parameter_value: float) -> ComparisonResult:
    metrics, comparisons = compare_with_stored_labels(np.array(stored), np.array(rerun))
    return ComparisonResult(
        system_name="system",
        case_name="case",
        attractors=comparisons,
        uncertainty_sigma_limit=None,
        parameter_value=parameter_value,
        classification_metrics=metrics,
    )


def _identical(parameter_value: float) -> ComparisonResult:
    labels = ["a"] * 500 + ["b"] * 500
    return _result(labels, labels, parameter_value)


def _two_classes_traded(parameter_value: float) -> ComparisonResult:
    """Every fraction unchanged, but 200 of 1000 labels moved: MCC 0.6."""
    stored = ["a"] * 500 + ["b"] * 500
    rerun = ["b"] * 100 + ["a"] * 400 + ["a"] * 100 + ["b"] * 400
    return _result(stored, rerun, parameter_value)


def _fraction_shifted(parameter_value: float) -> ComparisonResult:
    """Five samples moved from 'b' to 'a': beyond one sample and 0.1 points."""
    stored = ["a"] * 500 + ["b"] * 500
    rerun = ["a"] * 505 + ["b"] * 495
    return _result(stored, rerun, parameter_value)


@pytest.mark.parametrize("execution_target", TARGETS)
def test_mcc_is_checked_on_every_target(execution_target: ExecutionTarget) -> None:
    results = [_identical(1.0), _two_classes_traded(2.0)]
    with pytest.raises(
        AssertionError, match=rf"MCC 0\.6000 < {re.escape(str(MIN_MCC))} for ctx at parameter=2"
    ):
        assert_regression_checks(results, context="ctx", execution_target=execution_target)


@pytest.mark.parametrize("execution_target", TARGETS)
def test_fraction_tolerance_is_checked_on_every_target(execution_target: ExecutionTarget) -> None:
    with pytest.raises(AssertionError, match="Basin stability mismatch for ctx at parameter=1"):
        assert_regression_checks(
            [_fraction_shifted(1.0)], context="ctx", execution_target=execution_target
        )


@pytest.mark.parametrize("execution_target", TARGETS)
def test_checked_points_share_one_bonferroni_limit(execution_target: ExecutionTarget) -> None:
    results = [_identical(1.0), _identical(2.0)]
    assert_regression_checks(results, context="ctx", execution_target=execution_target)
    assert [result.uncertainty_sigma_limit for result in results] == [bonferroni_z_limit(4)] * 2
    assert all(result.gpu_exemption is None for result in results)


def test_gpu_exemption_records_the_exempt_point_without_checking_it() -> None:
    exemption = GpuExemption(parameter_values=(2.0,), reason="loose tolerance")
    results = [_identical(1.0), _two_classes_traded(2.0), _identical(3.0)]
    assert_regression_checks(
        results, context="ctx", execution_target=ExecutionTarget.GPU, gpu_exemption=exemption
    )
    assert results[1].uncertainty_sigma_limit is None
    assert results[1].gpu_exemption == "loose tolerance"
    assert results[1].to_dict()["gpu_exemption"] == "loose tolerance"
    assert results[0].uncertainty_sigma_limit == bonferroni_z_limit(4)
    assert results[2].uncertainty_sigma_limit == bonferroni_z_limit(4)
    assert "gpu_exemption" not in results[0].to_dict()


def test_gpu_exemption_does_not_apply_on_cpu() -> None:
    exemption = GpuExemption(parameter_values=(2.0,), reason="loose tolerance")
    with pytest.raises(AssertionError, match="MCC"):
        assert_regression_checks(
            [_identical(1.0), _two_classes_traded(2.0)],
            context="ctx",
            execution_target=ExecutionTarget.CPU,
            gpu_exemption=exemption,
        )


def test_gpu_exemption_only_covers_its_own_points() -> None:
    exemption = GpuExemption(parameter_values=(1.0,), reason="loose tolerance")
    with pytest.raises(AssertionError, match="at parameter=2"):
        assert_regression_checks(
            [_identical(1.0), _two_classes_traded(2.0)],
            context="ctx",
            execution_target=ExecutionTarget.GPU,
            gpu_exemption=exemption,
        )


def test_gpu_exemption_must_name_points_of_the_test() -> None:
    exemption = GpuExemption(parameter_values=(5.0,), reason="loose tolerance")
    with pytest.raises(AssertionError, match="names parameter 5.0"):
        assert_regression_checks(
            [_identical(1.0)],
            context="ctx",
            execution_target=ExecutionTarget.GPU,
            gpu_exemption=exemption,
        )
