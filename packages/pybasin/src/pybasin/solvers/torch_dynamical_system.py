"""Base class shared by the PyTorch continuous-time and discrete-time systems."""

from abc import ABC
from typing import Any, ClassVar, cast

import torch
import torch.nn as nn

from pybasin.protocols import TimeDomain
from pybasin.utils import AutoGetStrMixin


class TorchDynamicalSystem[P](AutoGetStrMixin, ABC, nn.Module):
    """Parameters, device handling and cache identity of a PyTorch dynamical system.

    Subclass :class:`~pybasin.solvers.torch_ode_system.ODESystem` for a continuous-time
    system or :class:`~pybasin.solvers.discrete_map_system.DiscreteMapSystem` for a
    discrete map, not this class.

    ``P`` is a type parameter representing the parameter dictionary type.

    :ivar params: Parameter dictionary.
    :ivar time_domain: ``"continuous"`` or ``"discrete"``, set by the subclass.
    """

    time_domain: ClassVar[TimeDomain]

    def __init__(self, params: P) -> None:
        super().__init__()  # type: ignore
        self.params = params

    def params_to_array(self) -> torch.Tensor:
        """
        Convert ``self.params`` to a flat tensor.

        Values are ordered by the TypedDict field declaration order.

        :return: Flat tensor of shape ``(n_params,)``.
        """
        p_dict = cast(dict[str, Any], self.params)
        return torch.tensor(list(p_dict.values()))
