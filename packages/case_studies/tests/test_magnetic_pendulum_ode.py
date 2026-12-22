"""Unit tests for the magnetic pendulum ODE and the case study's bin edges."""

import pytest
import torch
from case_studies.magnetic_pendulum.magnetic_pendulum_ode import MagneticPendulumODE
from case_studies.magnetic_pendulum.setup_magnetic_pendulum_system import (
    HISTOGRAM_BIN_EDGES_X,
    HISTOGRAM_BIN_EDGES_Y,
    PARAMS,
    TTR,
)

from pybasin.solvers.torchode_solver import TorchOdeSolver


def test_params_to_array_uses_current_values_in_declared_order() -> None:
    model = MagneticPendulumODE({"alpha": 0.2, "omega": 1.0, "d": 0.3, "gamma": 1.0})
    model.params.update({"gamma": 4.0, "d": 3.0, "omega": 2.0, "alpha": 1.0})

    torch.testing.assert_close(
        model.params_to_array(), torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64)
    )


def test_forward_uses_updated_damping() -> None:
    model = MagneticPendulumODE({"alpha": 0.2, "omega": 1.0, "d": 0.3, "gamma": 1.0})
    state = torch.tensor([0.1, -0.2, 0.7, -0.4], dtype=torch.float64)
    time = torch.tensor(0.0, dtype=torch.float64)
    original = model(time, state)

    model.params["alpha"] = 2.0
    difference = model(time, state) - original

    expected = torch.zeros_like(state)
    expected[2:] = -(2.0 - 0.2) * state[2:]
    torch.testing.assert_close(difference, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_params_to_array_uses_module_dtype(dtype: torch.dtype) -> None:
    model = MagneticPendulumODE({"alpha": 0.2, "omega": 1.0, "d": 0.3, "gamma": 1.0}).to(
        dtype=dtype
    )

    params = model.params_to_array()

    assert params.dtype == dtype
    assert params.device.type == "cpu"
    torch.testing.assert_close(params, torch.tensor([0.2, 1.0, 0.3, 1.0], dtype=dtype))


def test_magnet_count_is_part_of_the_cache_key() -> None:
    three = MagneticPendulumODE({"alpha": 0.2, "omega": 0.8, "d": 0.2, "gamma": 1.0})
    four = MagneticPendulumODE({"alpha": 0.2, "omega": 0.8, "d": 0.2, "gamma": 1.0}, n_magnets=4)

    assert three.get_str() != four.get_str()
    assert three.get_str().endswith("n_magnets=3")


def test_equilibria_lie_inside_single_bins_away_from_every_edge() -> None:
    """The bin edges assume one equilibrium near each magnet, at least 0.35 from every edge."""
    model = MagneticPendulumODE(PARAMS).to(dtype=torch.float64)
    near_magnets = torch.tensor(
        [[-0.5, 0.857, 0.0, 0.0], [-0.5, -0.857, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=torch.float64,
    )
    solver = TorchOdeSolver(t_span=(0, TTR), t_steps=2, device="cpu", cache_dir=None)

    _, trajectory = solver.integrate(model, near_magnets)

    final = trajectory[:, :2, -1]
    torch.testing.assert_close(
        final,
        torch.tensor([[-0.495, 0.858], [-0.495, -0.858], [0.990, 0.0]], dtype=torch.float64),
        rtol=0,
        atol=2e-3,
    )
    for axis, edges in enumerate([HISTOGRAM_BIN_EDGES_X, HISTOGRAM_BIN_EDGES_Y]):
        distances = (final[:, axis : axis + 1] - torch.tensor(edges, dtype=torch.float64)).abs()
        assert distances.min() >= 0.35
