from abc import abstractmethod
from typing import ClassVar, TypeVar

import torch

from pybasin.protocols import TimeDomain
from pybasin.solvers.torch_dynamical_system import TorchDynamicalSystem

P = TypeVar("P")


class ODESystem[P](TorchDynamicalSystem[P]):
    """
    Abstract base class for defining an ODE system.

    ``P`` is a type parameter representing the parameter dictionary type.
    Pass a ``TypedDict`` subclass for typed ``self.params`` access.

    ```python
    from typing import TypedDict


    class MyParams(TypedDict):
        alpha: float
        beta: float


    class MyODE(ODESystem[MyParams]):
        def __init__(self, params: MyParams):
            super().__init__(params)

        def ode(self, t: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
            alpha, beta = p[..., 0], p[..., 1]
            return torch.zeros_like(y)
    ```
    """

    time_domain: ClassVar[TimeDomain] = "continuous"

    @abstractmethod
    def ode(self, t: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        Right-hand side (RHS) for the ODE using PyTorch tensors.

        :param t: The current time (can be scalar or batch).
        :param y: The current state (can be shape (..., n)).
        :param p: Flat parameter array with shape ``(n_params,)`` built by
            ``params_to_array()``. Access individual parameters
            via ``p[..., i]`` to support batching.
        :return: The time derivatives with the same leading shape as y.
        """
        pass

    # TODO: review if forward is needed for a solver
    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Calls the ODE function in a manner consistent with nn.Module.

        When ``_batched_params`` is set (by the solver for parameter batching),
        it is used instead of ``params_to_array()``.
        """
        p = getattr(self, "_batched_params", None)
        if p is None:
            p = self.params_to_array()
        return self.ode(t, y, p)
