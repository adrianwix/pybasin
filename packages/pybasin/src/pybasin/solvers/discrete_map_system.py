"""Base class for discrete maps ``x_{n+1} = step(x_n, p)``."""

from abc import abstractmethod
from typing import ClassVar

import torch

from pybasin.protocols import TimeDomain
from pybasin.solvers.torch_dynamical_system import TorchDynamicalSystem


class DiscreteMapSystem[P](TorchDynamicalSystem[P]):
    """Abstract base class for discrete maps ``x_{n+1} = step(x_n, p)``.

    Iterated by :class:`~pybasin.solvers.discrete_map_solver.DiscreteMapSolver`, which
    ``BasinStabilityEstimator`` selects for a discrete map when no solver is given.
    ``get_str()``, and therefore the trajectory cache key, includes the source of
    :meth:`step`.

    ```python
    from typing import TypedDict


    class LogisticParams(TypedDict):
        r: float


    class LogisticMap(DiscreteMapSystem[LogisticParams]):
        def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            r = p[..., 0:1]
            return r * y * (1 - y)
    ```
    """

    time_domain: ClassVar[TimeDomain] = "discrete"

    @abstractmethod
    def step(self, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        One map iteration.

        :param y: Current state, shape ``(..., n_dims)``.
        :param p: Flat parameter array with shape ``(n_params,)`` built by
            ``params_to_array()``, or a per-batch-element array with a leading
            batch dimension. Access individual parameters via ``p[..., i]`` to
            support batching, exactly as in :meth:`ODESystem.ode`.
        :return: Next state, same shape as ``y``.
        """
        ...
