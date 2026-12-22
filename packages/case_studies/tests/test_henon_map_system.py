"""Unit tests for the Hénon map system and its mean-state featurizer."""

import math

import pytest
import torch
from case_studies.henon_map.henon_feature_extractor import (
    DIVERGENCE_SENTINEL,
    henon_mean_state_features,
)
from case_studies.henon_map.henon_map_system import HenonMap, henon_rule

from pybasin.solvers import DiscreteMapSolver


def test_henon_rule_matches_the_closed_form() -> None:
    state = torch.tensor([[0.3, -0.2], [1.5, 0.7]], dtype=torch.float64)

    result = henon_rule(state, (1.4, 0.3))

    expected = torch.tensor(
        [[1.0 - 1.4 * 0.3**2 - 0.2, 0.3 * 0.3], [1.0 - 1.4 * 1.5**2 + 0.7, 0.3 * 1.5]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_map_iterates_the_rule_with_float64_parameters() -> None:
    y0 = torch.tensor([[0.1, 0.2]], dtype=torch.float64)

    _, trajectory = DiscreteMapSolver(t_steps=3, device="cpu", cache_dir=None).integrate(
        HenonMap({"p1": 1.4, "p2": 0.3}), y0
    )

    first = henon_rule(y0, (1.4, 0.3))
    second = henon_rule(first, (1.4, 0.3))
    torch.testing.assert_close(trajectory[0, :, 1], first[0], rtol=0, atol=0)
    torch.testing.assert_close(trajectory[0, :, 2], second[0], rtol=0, atol=0)


def _trajectory(x: list[float], y: list[float]) -> torch.Tensor:
    return torch.tensor([[x, y]], dtype=torch.float64)


class TestMeanStateFeatures:
    def test_bounded_trajectory_gives_its_mean_state(self) -> None:
        features = henon_mean_state_features(_trajectory([0.1, 0.3], [0.2, 0.0]))

        torch.testing.assert_close(features, torch.tensor([[0.2, 0.1]], dtype=torch.float64))

    @pytest.mark.parametrize(
        "x",
        [[0.0, math.inf], [0.0, -math.inf], [0.0, math.nan], [5.0, 16.0]],
        ids=["inf", "minus-inf", "nan", "mean-above-10"],
    )
    def test_divergent_mean_gives_the_sentinel(self, x: list[float]) -> None:
        features = henon_mean_state_features(_trajectory(x, [0.0, 0.0]))

        torch.testing.assert_close(
            features, torch.tensor([DIVERGENCE_SENTINEL], dtype=torch.float64)
        )

    def test_a_state_above_10_with_a_mean_below_10_keeps_the_mean(self) -> None:
        features = henon_mean_state_features(_trajectory([12.0, 0.0, 0.0], [0.0, 0.0, 0.0]))

        torch.testing.assert_close(features, torch.tensor([[4.0, 0.0]], dtype=torch.float64))

    def test_a_finite_mean_below_minus_10_is_kept(self) -> None:
        """Late escape to large negative values: the mean is kept, and falls outside the
        case study's histogram grid, as in Attractors.jl."""
        features = henon_mean_state_features(_trajectory([0.0, -30.0], [0.0, 0.0]))

        torch.testing.assert_close(features, torch.tensor([[-15.0, 0.0]], dtype=torch.float64))
