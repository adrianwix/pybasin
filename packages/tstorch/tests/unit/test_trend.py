"""Accuracy, naming, compilation, and export tests for trend features."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import Tensor
from tstorch.calculators.torch_features_trend import (
    AggLinearTrend,
    AggLinearTrendParams,
    ArCoefficient,
    ArCoefficientParams,
    AugmentedDickeyFuller,
    AugmentedDickeyFullerParams,
    LinearTrend,
    LinearTrendParams,
    LinearTrendTimewise,
)

from ..utils.benchmark_utils import BenchmarkSeriesData
from ..utils.feature_specs import DOMAIN_FEATURES
from ..utils.unit_test_utils import (
    assert_feature_compiles_fullgraph,
    assert_feature_exports_cleanly,
    assert_feature_matches_tsfresh,
    assert_feature_names_are_valid,
    tsfresh_combiner_values,
)

FEATURES = {spec.name: spec for spec in DOMAIN_FEATURES["trend"]}

_LINEAR_TREND_PARAMS: list[LinearTrendParams] = [
    {"attr": "slope"},
    {"attr": "intercept"},
    {"attr": "rvalue"},
    {"attr": "pvalue"},
    {"attr": "stderr"},
]
_AGG_LINEAR_TREND_PARAMS: list[AggLinearTrendParams] = [
    {"chunk_size": 5, "f_agg": "mean", "attr": "slope"},
    {"chunk_size": 5, "f_agg": "var", "attr": "intercept"},
    {"chunk_size": 10, "f_agg": "min", "attr": "rvalue"},
    {"chunk_size": 10, "f_agg": "max", "attr": "pvalue"},
    {"chunk_size": 20, "f_agg": "mean", "attr": "stderr"},
    {"chunk_size": 50, "f_agg": "mean", "attr": "pvalue"},
    {"chunk_size": 100, "f_agg": "var", "attr": "slope"},
    {"chunk_size": 250, "f_agg": "max", "attr": "intercept"},
]
_AGG_LINEAR_TREND_TSFRESH_PARAMS = [
    {
        "chunk_len": param["chunk_size"],
        "f_agg": param["f_agg"],
        "attr": param["attr"],
    }
    for param in _AGG_LINEAR_TREND_PARAMS
]
_AR_COEFFICIENT_PARAMS: list[ArCoefficientParams] = [
    {"k": 3, "coeff": 0},
    {"k": 3, "coeff": 1},
    {"k": 3, "coeff": 2},
    {"k": 3, "coeff": 3},
    {"k": 5, "coeff": 0},
    {"k": 5, "coeff": 2},
    {"k": 5, "coeff": 5},
    {"k": 5, "coeff": 6},
]
_ADF_PARAMS: list[AugmentedDickeyFullerParams] = [
    {"attr": "teststat"},
    {"attr": "pvalue"},
    {"attr": "usedlag"},
    {"attr": "teststat", "autolag": "BIC"},
    {"attr": "pvalue", "autolag": "BIC"},
    {"attr": "usedlag", "autolag": "t-stat"},
    {"attr": "teststat", "autolag": "t-stat"},
    {"attr": "pvalue", "autolag": None},
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_linear_trend_matches_tsfresh(
    canonical_trajectories: BenchmarkSeriesData,
    dtype: torch.dtype,
) -> None:
    assert_feature_matches_tsfresh(
        LinearTrend,
        FEATURES["linear_trend"],
        canonical_trajectories,
        _LINEAR_TREND_PARAMS,
        input_dtype=dtype,
    )


def test_linear_trend_compiles_fullgraph(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_compiles_fullgraph(
        "linear_trend",
        LinearTrend,
        [{"attr": "slope"}],
        y_bst,
    )


def test_linear_trend_exports_cleanly(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_exports_cleanly(
        "linear_trend",
        LinearTrend,
        [{"attr": "slope"}],
        y_bst,
    )


def test_linear_trend_has_valid_names() -> None:
    assert_feature_names_are_valid("linear_trend", LinearTrend, _LINEAR_TREND_PARAMS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_linear_trend_timewise_matches_tsfresh(
    canonical_trajectories: BenchmarkSeriesData,
    dtype: torch.dtype,
) -> None:
    assert_feature_matches_tsfresh(
        LinearTrendTimewise,
        FEATURES["linear_trend_timewise"],
        canonical_trajectories,
        _LINEAR_TREND_PARAMS,
        input_dtype=dtype,
    )


def test_linear_trend_timewise_compiles_fullgraph(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_compiles_fullgraph(
        "linear_trend_timewise",
        LinearTrendTimewise,
        [{"attr": "slope"}],
        y_bst,
    )


def test_linear_trend_timewise_exports_cleanly(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_exports_cleanly(
        "linear_trend_timewise",
        LinearTrendTimewise,
        [{"attr": "slope"}],
        y_bst,
    )


def test_linear_trend_timewise_has_valid_names() -> None:
    assert_feature_names_are_valid(
        "linear_trend_timewise",
        LinearTrendTimewise,
        _LINEAR_TREND_PARAMS,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_agg_linear_trend_matches_tsfresh(
    canonical_trajectories: BenchmarkSeriesData,
    dtype: torch.dtype,
) -> None:
    assert_feature_matches_tsfresh(
        AggLinearTrend,
        FEATURES["agg_linear_trend"],
        canonical_trajectories,
        _AGG_LINEAR_TREND_PARAMS,
        tsfresh_params=_AGG_LINEAR_TREND_TSFRESH_PARAMS,
        input_dtype=dtype,
        atol=6.0e-3 if dtype == torch.float32 else 1.0e-3,
    )


def test_agg_linear_trend_compiles_fullgraph(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_compiles_fullgraph(
        "agg_linear_trend",
        AggLinearTrend,
        [{"chunk_size": 5, "f_agg": "mean", "attr": "slope"}],
        y_bst,
    )


def test_agg_linear_trend_exports_cleanly(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_exports_cleanly(
        "agg_linear_trend",
        AggLinearTrend,
        [{"chunk_size": 5, "f_agg": "mean", "attr": "slope"}],
        y_bst,
    )


def test_agg_linear_trend_has_valid_names() -> None:
    assert_feature_names_are_valid(
        "agg_linear_trend",
        AggLinearTrend,
        _AGG_LINEAR_TREND_PARAMS,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_ar_coefficient_matches_tsfresh(
    canonical_trajectories: BenchmarkSeriesData,
    dtype: torch.dtype,
) -> None:
    assert_feature_matches_tsfresh(
        ArCoefficient,
        FEATURES["ar_coefficient"],
        canonical_trajectories,
        _AR_COEFFICIENT_PARAMS,
        input_dtype=dtype,
        atol=1.5e-1 if dtype == torch.float32 else 1.0e-3,
    )


def test_ar_coefficient_compiles_fullgraph(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_compiles_fullgraph(
        "ar_coefficient",
        ArCoefficient,
        [{"k": 3, "coeff": 1}],
        y_bst,
    )


def test_ar_coefficient_exports_cleanly(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_exports_cleanly(
        "ar_coefficient",
        ArCoefficient,
        [{"k": 3, "coeff": 1}],
        y_bst,
    )


def test_ar_coefficient_has_valid_names() -> None:
    assert_feature_names_are_valid(
        "ar_coefficient",
        ArCoefficient,
        _AR_COEFFICIENT_PARAMS,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_augmented_dickey_fuller_matches_tsfresh(
    canonical_trajectories: BenchmarkSeriesData,
    dtype: torch.dtype,
) -> None:
    assert_feature_matches_tsfresh(
        AugmentedDickeyFuller,
        FEATURES["augmented_dickey_fuller"],
        canonical_trajectories,
        _ADF_PARAMS,
        input_dtype=dtype,
        atol=2.0 if dtype == torch.float32 else 1.0e-3,
    )


def test_augmented_dickey_fuller_is_nan_only_for_constant_series() -> None:
    varying = torch.randn(64, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    x = torch.stack((
        varying,
        torch.full_like(varying, 2.5),
        torch.zeros_like(varying),
        varying.flip(0),
    )).unsqueeze(1)
    feature = AugmentedDickeyFuller(_ADF_PARAMS)
    result = feature(x)
    assert torch.isnan(result[1:3]).all()
    torch.testing.assert_close(result[[0, 3]], feature(x[[0, 3]]))
    assert torch.isfinite(result[[0, 3]]).all()


@pytest.mark.parametrize(
    "feature",
    [ArCoefficient(_AR_COEFFICIENT_PARAMS[:4]), AugmentedDickeyFuller(_ADF_PARAMS)],
    ids=["ar_coefficient", "augmented_dickey_fuller"],
)
def test_series_that_settles_leaves_the_rest_of_the_batch_unchanged(
    feature: Callable[[Tensor], Tensor],
) -> None:
    varying = torch.randn(64, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    settled = torch.zeros_like(varying)
    settled[0] = 1.0
    x = torch.stack((varying, settled)).unsqueeze(1)
    torch.testing.assert_close(feature(x)[:1], feature(x[:1]))


def _smooth_series() -> Tensor:
    t = torch.linspace(0.0, 60.0, 1000)
    return (torch.exp(-0.03 * t) * torch.cos(t)).view(1, 1, -1)


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_ar_coefficient_float32_matches_tsfresh_for_smooth_series(device: str) -> None:
    x = _smooth_series()
    torch.testing.assert_close(
        ArCoefficient(_AR_COEFFICIENT_PARAMS)(x.to(device)).cpu(),
        tsfresh_combiner_values(FEATURES["ar_coefficient"], x, _AR_COEFFICIENT_PARAMS),
        atol=1e-4,
        rtol=1e-4,
        equal_nan=True,
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_ar_coefficient_of_constant_series_matches_tsfresh(dtype: torch.dtype, device: str) -> None:
    varying = torch.randn(64, generator=torch.Generator().manual_seed(1), dtype=dtype)
    values = (2.5, 0.1, 0.0, -3.0, 1.0e6)
    x = torch.stack((varying, *(torch.full_like(varying, value) for value in values))).unsqueeze(1)
    result = ArCoefficient(_AR_COEFFICIENT_PARAMS)(x.to(device)).cpu()
    torch.testing.assert_close(
        result,
        tsfresh_combiner_values(FEATURES["ar_coefficient"], x, _AR_COEFFICIENT_PARAMS),
        atol=1e-6,
        rtol=1e-6,
        equal_nan=True,
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_augmented_dickey_fuller_float32_matches_tsfresh_for_smooth_series(device: str) -> None:
    x = _smooth_series()
    torch.testing.assert_close(
        AugmentedDickeyFuller(_ADF_PARAMS)(x.to(device)).cpu(),
        tsfresh_combiner_values(FEATURES["augmented_dickey_fuller"], x, _ADF_PARAMS),
        atol=1e-4,
        rtol=1e-4,
    )


def test_augmented_dickey_fuller_compiles_fullgraph(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_compiles_fullgraph(
        "augmented_dickey_fuller",
        AugmentedDickeyFuller,
        [{"attr": "teststat"}],
        y_bst,
    )


def test_augmented_dickey_fuller_exports_cleanly(
    canonical_trajectories: BenchmarkSeriesData,
) -> None:
    y_bst = next(iter(canonical_trajectories.case_tensors.values()))
    assert_feature_exports_cleanly(
        "augmented_dickey_fuller",
        AugmentedDickeyFuller,
        [{"attr": "teststat"}],
        y_bst,
    )


def test_augmented_dickey_fuller_has_valid_names() -> None:
    assert_feature_names_are_valid(
        "augmented_dickey_fuller",
        AugmentedDickeyFuller,
        _ADF_PARAMS,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["float32", "float64"])
def test_trend_cuda_matches_cpu(dtype: torch.dtype) -> None:
    x = torch.randn(
        4,
        3,
        128,
        generator=torch.Generator().manual_seed(123),
        dtype=dtype,
    )
    features: tuple[tuple[str, Callable[[Tensor], Tensor]], ...] = (
        ("linear_trend", LinearTrend(_LINEAR_TREND_PARAMS)),
        ("linear_trend_timewise", LinearTrendTimewise(_LINEAR_TREND_PARAMS)),
        ("agg_linear_trend", AggLinearTrend(_AGG_LINEAR_TREND_PARAMS)),
        ("ar_coefficient", ArCoefficient(_AR_COEFFICIENT_PARAMS)),
        ("augmented_dickey_fuller", AugmentedDickeyFuller(_ADF_PARAMS)),
    )
    tolerance = 3.0e-5 if dtype == torch.float32 else 1.0e-12
    for feature_name, feature in features:
        expected = feature(x)
        result = feature(x.cuda()).cpu()
        assert result.dtype == dtype, feature_name
        torch.testing.assert_close(
            result,
            expected,
            atol=tolerance,
            rtol=tolerance,
            equal_nan=True,
            msg=feature_name,
        )
