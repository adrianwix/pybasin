"""The Hénon map as a `DiscreteMapSystem`, iterated by `DiscreteMapSolver`.

    x' = 1 - p1*x^2 + y
    y' = p2*x

This is the map of Hénon (1976), "A two-dimensional mapping with a strange attractor",
Commun. Math. Phys. 50, 69-77, https://doi.org/10.1007/BF01608556, with ``a = p1``,
``b = p2`` (``a = 1.4``, ``b = 0.3`` in the original paper).

`henon_rule` is the rule of Attractors.jl v1.38.4 `test/mapping/histogram_grouping.jl:6`.
"""

from typing import TypedDict

import torch

from pybasin.solvers.discrete_map_system import DiscreteMapSystem

HENON_DEFAULT_P: tuple[float, float] = (1.4, 0.3)


def henon_rule(
    state: torch.Tensor,
    p: tuple[float, float] | tuple[torch.Tensor, torch.Tensor] = HENON_DEFAULT_P,
) -> torch.Tensor:
    """One Hénon map step: ``x' = 1 - p1*x^2 + y``, ``y' = p2*x``.

    :param state: Current state, shape ``(..., 2)``.
    :param p: Map parameters ``(p1, p2)``.
    :return: Next state, shape ``(..., 2)``.
    """
    p1, p2 = p
    x, y = state[..., 0], state[..., 1]
    return torch.stack([1.0 - p1 * x**2 + y, p2 * x], dim=-1)


class HenonMapParams(TypedDict):
    """Parameters for the Hénon map."""

    p1: float
    p2: float


class HenonMap(DiscreteMapSystem[HenonMapParams]):
    """`henon_rule` as a `DiscreteMapSystem` for use with `DiscreteMapSolver`.

    `DiscreteMapSolver` iterates in the dtype of the initial conditions, so the
    precision is the caller's choice: float32 for the samplers' default output, float64
    when the initial conditions are float64.
    """

    def params_to_array(self) -> torch.Tensor:
        """Build ``[p1, p2]`` in float64.

        `DiscreteMapSolver` casts the parameters to the dtype of the state. Building them
        in float64 means a float64 run iterates with the parameters exactly as given,
        whereas the default ``torch.tensor`` construction would round them to float32
        first.

        :return: Tensor ``[p1, p2]``, dtype float64.
        """
        return torch.tensor([self.params["p1"], self.params["p2"]], dtype=torch.float64)

    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        :param y: Current state, shape ``(..., 2)``.
        :param p: Parameter tensor of shape ``(..., 2)`` ordered as ``[p1, p2]``.
        :return: Next state, shape ``(..., 2)``.
        """
        return henon_rule(y, (p[..., 0], p[..., 1]))
