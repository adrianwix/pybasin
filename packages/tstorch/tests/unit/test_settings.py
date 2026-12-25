"""Tests for the `settings` presets consumed by `TorchFeatureExtractor`."""

from __future__ import annotations

import math

import pytest
import torch
from tstorch.calculators.torch_features_statistical import Quantile
from tstorch.settings import DYNAMICAL_SYSTEM_FEATURES_CONFIG
from tstorch.torch_feature_extractor import TorchFeatureExtractor


def test_dynamical_system_fc_parameters_distinguishes_fixed_point_from_limit_cycle() -> None:
    """`DYNAMICAL_SYSTEM_FEATURES_CONFIG` should yield 7 features per state and produce
    values consistent with its stated purpose: separating a fixed point (near-zero
    variance/amplitude) from a limit cycle (oscillating, non-zero variance/amplitude).
    """
    batch_size, n_states, n_steps = 4, 2, 500
    t = torch.linspace(0, 20 * math.pi, n_steps)

    y = torch.empty(batch_size, n_states, n_steps)
    y[:, 0, :] = 1.0  # state 0: fixed point (constant trajectory)
    y[:, 1, :] = 2.0 * torch.sin(t)  # state 1: limit cycle (periodic oscillation)

    extractor = TorchFeatureExtractor(
        features=DYNAMICAL_SYSTEM_FEATURES_CONFIG,
        use_compile=False,
    )
    features = extractor.extract_features(y)
    names = extractor.feature_names

    assert features.shape == (batch_size, n_states * 7)
    assert len(names) == n_states * 7

    for state_idx in range(n_states):
        prefix = f"state_{state_idx}__"
        state_names = [name for name in names if name.startswith(prefix)]
        base_names = [name[len(prefix) :].split("__")[0] for name in state_names]
        assert sorted(base_names) == sorted(
            ["variance", "amplitude", "mean", "linear_trend", "spectral_frequency_ratio"]
            + ["autocorrelation_periodicity"] * 2
        )

    def value_of(state_idx: int, base_name: str) -> torch.Tensor:
        prefix = f"state_{state_idx}__{base_name}"
        (col,) = [i for i, name in enumerate(names) if name.startswith(prefix)]
        return features[:, col]

    fp_variance = value_of(0, "variance")
    lc_variance = value_of(1, "variance")
    fp_amplitude = value_of(0, "amplitude")
    lc_amplitude = value_of(1, "amplitude")

    assert torch.all(fp_variance < 1e-6)
    assert torch.all(lc_variance > fp_variance)
    assert torch.all(fp_amplitude < 1e-6)
    assert torch.all(lc_amplitude > 1.0)


def test_parametrized_feature_without_params_uses_the_class_defaults() -> None:
    x = torch.randn(2, 1, 64, generator=torch.Generator().manual_seed(0))
    extractor = TorchFeatureExtractor(features={"quantile": None}, use_compile=False)
    features = extractor.extract_features(x)
    quantile = Quantile()
    assert extractor.feature_names == [f"state_0__{name}" for name in quantile.names]
    torch.testing.assert_close(features, quantile(x)[:, 0])


def test_parametrized_feature_without_defaults_names_the_missing_params() -> None:
    extractor = TorchFeatureExtractor(features={"change_quantiles": None}, use_compile=False)
    with pytest.raises(ValueError, match="change_quantiles has no default parameters"):
        extractor.extract_features(torch.zeros(1, 1, 16))
