import pytest
import torch
from case_studies.magnetic_pendulum.magnetic_pendulum_ode import MagneticPendulumODE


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
