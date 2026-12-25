"""Numerical-accuracy tests for `tstorch.calculators.torch_features_dynamical`."""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor
from tstorch.calculators.torch_features_dynamical import (
    correlation_dimension,
    max_langevin_fixed_point,
)


def _reference_correlation_dimension(series: Tensor, emb_dim: int, n_rvals: int) -> Tensor:
    """Grassberger-Procaccia slope over radii from 0.1 to 0.5 standard deviations."""
    distances = torch.pdist(series.unfold(0, emb_dim, 1))
    log_radii = (
        torch.linspace(math.log(0.1), math.log(0.5), n_rvals, dtype=series.dtype)
        + series.std().log()
    )
    sums = (distances[:, None] <= log_radii.exp()).to(series.dtype).mean(dim=0)
    log_radii, log_sums = log_radii[sums > 0], sums[sums > 0].log()
    centered = log_radii - log_radii.mean()
    return (centered * log_sums).sum() / centered.square().sum()


@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.float32, 1e-3), (torch.float64, 1e-8)],
    ids=["float32", "float64"],
)
def test_correlation_dimension_computes_in_the_input_dtype(
    dtype: torch.dtype, tolerance: float
) -> None:
    x = torch.randn(2, 1, 200, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    expected = torch.stack([_reference_correlation_dimension(row[0], 4, 50) for row in x])
    torch.testing.assert_close(
        correlation_dimension(x.to(dtype)),
        expected.view(2, 1, 1).to(dtype),
        atol=tolerance,
        rtol=tolerance,
    )


def test_max_langevin_fixed_point_defaults_to_a_cubic_model() -> None:
    x = torch.randn(2, 1, 200, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    torch.testing.assert_close(
        max_langevin_fixed_point(x), max_langevin_fixed_point(x, r=30.0, m=3), equal_nan=True
    )
