"""Torch-native autoregressive model fitting."""

from __future__ import annotations

import torch
from torch import Tensor

from tstorch.statsmodels.regression.linear_model import ols_parameters


def auto_reg(x: Tensor, lags: int) -> Tensor:
    """Fit a batched autoregressive model with a constant trend.

    A constant series gets the fit of least norm.

    Args:
        x: Tensor whose final axis contains observations.
        lags: Maximum autoregressive lag.

    Returns:
        Tensor containing the intercept followed by lag coefficients.
    """
    windows = x.unfold(-1, lags + 1, 1)
    y = windows[..., -1]
    lagged = windows[..., :-1].flip(-1)
    ones = torch.ones(*lagged.shape[:-1], 1, dtype=x.dtype, device=x.device)
    design = torch.cat((ones, lagged), dim=-1)
    parameters = ols_parameters(y, design)
    # Every column of a constant series is a multiple of the ones column, so its fit is not
    # unique. The least-norm fit of value c is c / (1 + lags * c^2) times (1, c, ..., c).
    row = design[..., 0, :]
    least_norm = row * (y[..., :1] / row.square().sum(dim=-1, keepdim=True))
    constant = x.amax(dim=-1, keepdim=True) == x.amin(dim=-1, keepdim=True)
    return torch.where(constant, least_norm, parameters)
