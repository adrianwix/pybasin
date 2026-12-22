"""Unit tests for `DiscreteMapSolver` and the `DiscreteMapSystem` contract."""

import importlib.util
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import pytest
import torch
from sklearn.neighbors import KNeighborsClassifier
from test_support import requires_cuda

from pybasin.basin_stability_estimator import BasinStabilityEstimator
from pybasin.feature_extractors.feature_extractor import FeatureExtractor
from pybasin.plotters.matplotlib_plotter import MatplotlibPlotter
from pybasin.predictors import PairwiseComparisonClusterer
from pybasin.regions import BoxRegion
from pybasin.samplers import UniformRandomSampler
from pybasin.solution import Solution
from pybasin.solvers import (
    DiscreteMapSolver,
    DiscreteMapSystem,
    ODESystem,
    ScipyParallelSolver,
    TorchDiffEqSolver,
    TorchOdeSolver,
)
from pybasin.template_integrator import TemplateIntegrator


class IncrementParams(TypedDict):
    increment: float


class GainParams(TypedDict):
    gain: float


class IncrementMap(DiscreteMapSystem[IncrementParams]):
    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return y + p[..., 0:1]


class TanhMap(DiscreteMapSystem[GainParams]):
    """Two stable fixed points per coordinate, at about ±0.957 for gain 2."""

    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return torch.tanh(p[..., 0:1] * y)


class QuadraticMap(DiscreteMapSystem[GainParams]):
    """``y -> 1 - gain * y * y``, chaotic on [-1, 1] for gain 1.9."""

    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return 1.0 - p[..., 0:1] * (y * y)


class DecayODE(ODESystem[IncrementParams]):
    def ode(self, t: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return -y


class FinalStateExtractor(FeatureExtractor):
    def extract_features(self, solution: Solution) -> torch.Tensor:
        return solution.y[..., -1]


def _load_map_class(directory: Path, module_name: str, body: str) -> type[IncrementMap]:
    """Import a class named ``EditedMap`` from a new source file whose ``step`` returns ``body``.

    The class lives in a real file so that ``inspect.getsource`` can read its ``step``.
    """
    path = directory / f"{module_name}.py"
    path.write_text(
        "import torch\n"
        "from pybasin.solvers import DiscreteMapSystem\n\n\n"
        "class EditedMap(DiscreteMapSystem):\n"
        "    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:\n"
        f"        return {body}\n"
    )
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EditedMap


@pytest.fixture
def original_and_edited_maps(tmp_path: Path) -> tuple[IncrementMap, IncrementMap]:
    """Two maps with the same class name and parameters, differing only in ``step``."""
    original = _load_map_class(tmp_path, "original_map", "y + p[..., 0:1]")
    edited = _load_map_class(tmp_path, "edited_map", "y - p[..., 0:1]")
    return original({"increment": 1.0}), edited({"increment": 1.0})


class TestClone:
    def test_clone_preserves_iterates(self) -> None:
        solver = DiscreteMapSolver(t_steps=4, device="cpu", cache_dir=None)
        clone = solver.clone(device="cpu", t_steps_factor=1, cache_dir=None)

        times, trajectory = clone.integrate(IncrementMap({"increment": 2.0}), torch.tensor([[1.0]]))

        assert clone.t_span == solver.t_span == (0, 3)
        assert clone.t_steps == solver.t_steps == 4
        torch.testing.assert_close(times, torch.tensor([0.0, 1.0, 2.0, 3.0]))
        torch.testing.assert_close(trajectory, torch.tensor([[[1.0, 3.0, 5.0, 7.0]]]))

    def test_save_grid_is_not_refinable(self) -> None:
        assert DiscreteMapSolver(t_steps=4, cache_dir=None).refinable_save_grid is False

    @pytest.mark.parametrize("factor", [0, 2, 10, -1])
    def test_clone_rejects_refinement(self, factor: int) -> None:
        solver = DiscreteMapSolver(t_steps=4, device="cpu", cache_dir=None)

        with pytest.raises(ValueError, match="t_steps_factor must be 1"):
            solver.clone(t_steps_factor=factor)


class TestTimeDomain:
    def test_map_and_solver_declare_discrete_time(self) -> None:
        assert IncrementMap.time_domain == "discrete"
        assert DiscreteMapSolver.time_domain == "discrete"

    def test_rejects_a_continuous_system(self) -> None:
        solver = DiscreteMapSolver(t_steps=4, device="cpu", cache_dir=None)

        with pytest.raises(TypeError, match="continuous-time system"):
            solver.integrate(DecayODE({"increment": 0.0}), torch.tensor([[1.0]]))

    @pytest.mark.parametrize(
        "solver",
        [
            TorchDiffEqSolver(t_span=(0, 1), t_steps=4, device="cpu", cache_dir=None),
            TorchOdeSolver(t_span=(0, 1), t_steps=4, device="cpu", cache_dir=None),
            ScipyParallelSolver(t_span=(0, 1), t_steps=4, device="cpu", n_jobs=1, cache_dir=None),
        ],
        ids=["torchdiffeq", "torchode", "scipy"],
    )
    def test_continuous_solvers_reject_a_map(
        self, solver: TorchDiffEqSolver | TorchOdeSolver | ScipyParallelSolver
    ) -> None:
        with pytest.raises(TypeError, match="discrete-time system"):
            solver.integrate(IncrementMap({"increment": 1.0}), torch.tensor([[1.0]]))

    def test_estimator_defaults_to_the_map_solver(self) -> None:
        bse = BasinStabilityEstimator(
            n=8,
            ode_system=IncrementMap({"increment": 1.0}),
            sampler=UniformRandomSampler(BoxRegion([0.0], [1.0]), device="cpu"),
            feature_extractor=FinalStateExtractor(time_steady=0),
            predictor=PairwiseComparisonClusterer(threshold=0.5, rescale_features=False),
            feature_selector=None,
        )
        bse.run()

        assert isinstance(bse.solver, DiscreteMapSolver)
        assert bse.solution is not None
        assert bse.solution.y.shape == (8, 1, 1000)


class TestCacheKey:
    def test_get_str_contains_the_step_source(self) -> None:
        text = TanhMap({"gain": 2.0}).get_str()

        assert text.startswith("TanhMap:")
        assert "torch.tanh(p[..., 0:1] * y)" in text

    def test_editing_step_changes_get_str(
        self, original_and_edited_maps: tuple[IncrementMap, IncrementMap]
    ) -> None:
        original, edited = original_and_edited_maps

        assert type(original).__name__ == type(edited).__name__ == "EditedMap"
        assert original.get_str() != edited.get_str()

    def test_editing_step_misses_the_trajectory_cache(
        self, tmp_path: Path, original_and_edited_maps: tuple[IncrementMap, IncrementMap]
    ) -> None:
        original, edited = original_and_edited_maps
        y0 = torch.tensor([[1.0]])
        cache_dir = str(tmp_path / "cache")

        _, first = DiscreteMapSolver(t_steps=3, device="cpu", cache_dir=cache_dir).integrate(
            original, y0
        )
        _, second = DiscreteMapSolver(t_steps=3, device="cpu", cache_dir=cache_dir).integrate(
            edited, y0
        )

        torch.testing.assert_close(first, torch.tensor([[[1.0, 2.0, 3.0]]]))
        torch.testing.assert_close(second, torch.tensor([[[1.0, 0.0, -1.0]]]))


class TestIteration:
    def test_batched_params_follow_ic_major_order(self) -> None:
        solver = DiscreteMapSolver(t_steps=3, device="cpu", cache_dir=None)
        y0 = torch.tensor([[0.0], [10.0]])
        params = torch.tensor([[1.0], [-1.0], [5.0]])

        _, trajectory = solver.integrate(IncrementMap({"increment": 0.0}), y0, params)

        expected_final = torch.tensor([2.0, -2.0, 10.0, 12.0, 8.0, 20.0])
        assert trajectory.shape == (6, 1, 3)
        torch.testing.assert_close(trajectory[:, 0, -1], expected_final)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_iterates_in_the_dtype_of_the_initial_conditions(self, dtype: torch.dtype) -> None:
        solver = DiscreteMapSolver(t_steps=3, device="cpu", cache_dir=None)
        params = torch.tensor([[0.1]], dtype=torch.float64)

        _, trajectory = solver.integrate(
            IncrementMap({"increment": 0.0}), torch.tensor([[0.2]], dtype=dtype), params
        )

        assert trajectory.dtype == dtype
        increment = torch.tensor(0.1, dtype=dtype)
        start = torch.tensor(0.2, dtype=dtype)
        assert trajectory[0, 0, -1].item() == ((start + increment) + increment).item()


class TestPlotter:
    def test_template_plots_use_every_iterate(self) -> None:
        plt.switch_backend("Agg")
        params: GainParams = {"gain": 2.0}
        bse = BasinStabilityEstimator(
            n=20,
            ode_system=TanhMap(params),
            sampler=UniformRandomSampler(BoxRegion([-1.0, -1.0], [1.0, 1.0]), device="cpu"),
            solver=DiscreteMapSolver(t_steps=20, device="cpu", cache_dir=None),
            feature_extractor=FinalStateExtractor(time_steady=0),
            predictor=KNeighborsClassifier(n_neighbors=1),
            template_integrator=TemplateIntegrator(
                template_y0=[[-0.5, -0.5], [0.5, 0.5]], labels=["neg", "pos"], ode_params=params
            ),
            feature_selector=None,
        )
        bse.run()
        plotter = MatplotlibPlotter(bse)

        phase = plotter.plot_templates_phase_space(x_var=0, y_var=1, time_range=(0, 19))
        trajectories = plotter.plot_templates_trajectories(plotted_var=0)

        line = phase.axes[0].get_lines()[0]
        assert len(line.get_xdata()) == 20  # pyright: ignore[reportArgumentType]
        assert trajectories.axes
        plt.close("all")


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_orbit_matches_cpu(dtype: torch.dtype) -> None:
    """A map built from additions and multiplications gives the same orbit on CUDA as on CPU,
    bit for bit, even where it is chaotic."""
    y0 = torch.linspace(-0.9, 0.9, 64, dtype=dtype).reshape(32, 2)
    system = QuadraticMap({"gain": 1.9})

    _, cpu = DiscreteMapSolver(t_steps=200, device="cpu", cache_dir=None).integrate(system, y0)
    _, cuda = DiscreteMapSolver(t_steps=200, device="cuda", cache_dir=None).integrate(
        system, y0.to("cuda")
    )

    assert cuda.device.type == "cuda"
    assert torch.equal(cuda.cpu(), cpu)
