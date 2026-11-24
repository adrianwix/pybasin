import pytest
import torch

from pybasin.solvers.discrete_map_solver import DiscreteMapSolver
from pybasin.solvers.discrete_map_system import DiscreteMapSystem


class IncrementMap(DiscreteMapSystem[dict[str, float]]):
    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return y + p[0]


def test_clone_preserves_trajectory_horizon() -> None:
    solver = DiscreteMapSolver(t_steps=4, device="cpu", cache_dir=None)
    clone = solver.clone(device="cpu", t_steps_factor=1, cache_dir=None)
    system = IncrementMap({"increment": 2.0})
    initial = torch.tensor([[1.0]])

    times, trajectory = clone.integrate(system, initial)

    assert clone.t_span == solver.t_span == (0, 3)
    assert clone.t_steps == solver.t_steps == 4
    torch.testing.assert_close(times, torch.tensor([0.0, 1.0, 2.0, 3.0]))
    torch.testing.assert_close(trajectory, torch.tensor([[[1.0, 3.0, 5.0, 7.0]]]))


@pytest.mark.parametrize("factor", [0, 2, -1])
def test_clone_rejects_changed_resolution(factor: int) -> None:
    solver = DiscreteMapSolver(t_steps=4, device="cpu", cache_dir=None)

    with pytest.raises(ValueError, match="t_steps_factor=1"):
        solver.clone(t_steps_factor=factor)
