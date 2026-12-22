"""Solver that iterates a discrete map."""

from typing import Any, ClassVar

import torch

from pybasin.constants import DEFAULT_CACHE_DIR, UNSET
from pybasin.protocols import TimeDomain
from pybasin.solvers.base import Solver
from pybasin.solvers.discrete_map_system import DiscreteMapSystem


class DiscreteMapSolver(Solver):
    """Iterates a :class:`~pybasin.solvers.discrete_map_system.DiscreteMapSystem`, one
    unit of time per map iteration: ``save_ts = [0, 1, 2, ..., t_steps - 1]``, computed by
    calling ``step()`` repeatedly from the initial condition.

    The iteration runs in the dtype of the initial conditions; the parameters are cast
    to that dtype. A map has no states between iterates, so ``refinable_save_grid`` is
    ``False``.
    """

    time_domain: ClassVar[TimeDomain] = "discrete"

    def __init__(
        self,
        t_steps: int = 1000,
        device: str | None = None,
        cache_dir: str | None = DEFAULT_CACHE_DIR,
    ):
        """
        :param t_steps: Number of map states to record, including the initial one.
            Iterates ``step()`` exactly ``t_steps - 1`` times.
        :param device: Device to use ('cuda', 'cpu', or None for auto-detect).
        :param cache_dir: Directory for caching integration results. ``None`` disables caching.
        """
        super().__init__(
            t_span=(0, t_steps - 1),
            t_steps=t_steps,
            device=device,
            rtol=0.0,
            atol=0.0,
            cache_dir=cache_dir,
            t_eval=None,
        )

    @property
    def refinable_save_grid(self) -> bool:
        """``False``: the save grid is the map's integer iterates."""
        return False

    def clone(
        self,
        *,
        device: str | None = None,
        t_steps_factor: int = 1,
        cache_dir: str | None | object = UNSET,
    ) -> "DiscreteMapSolver":
        """Create a copy with the same iterates and optional device or cache settings.

        :param device: Target device ('cpu', 'cuda'). If None, keeps the current device.
        :param t_steps_factor: Must be 1, since ``refinable_save_grid`` is ``False``.
        :param cache_dir: Override cache directory. Pass ``None`` to disable caching.
            If not provided, keeps the current setting.
        :return: New solver instance.
        :raises ValueError: If ``t_steps_factor`` is not 1.
        """
        if t_steps_factor != 1:
            raise ValueError(
                "DiscreteMapSolver saves every map iterate, so its save grid cannot be "
                "refined: t_steps_factor must be 1. Check refinable_save_grid before refining."
            )
        effective_cache_dir = self._cache_dir if cache_dir is UNSET else cache_dir
        return DiscreteMapSolver(
            t_steps=self.t_steps,
            device=device or self._device_str,
            cache_dir=effective_cache_dir,  # type: ignore[arg-type]
        )

    def _integrate(  # type: ignore[override]
        self,
        ode_system: DiscreteMapSystem[Any],
        y0: torch.Tensor,
        save_ts: torch.Tensor,
        params: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Iterate ``ode_system.step()`` once per unit of ``save_ts``.

        :param ode_system: A :class:`DiscreteMapSystem`; ``integrate`` has already
            checked the time domain.
        :param y0: Initial conditions with shape (batch, n_dims).
        :param save_ts: Save-region time points; must be exactly ``[0, 1, ..., t_steps - 1]``
            (:class:`DiscreteMapSolver` does not support ``t_eval`` sub-windowing).
        :param params: Pre-expanded parameters of shape ``(B*P, n_params)``.
        :return: ``(save_ts, y_values)`` where ``y_values`` has shape ``(batch, n_dims, t_steps)``.
        :raises ValueError: If ``save_ts`` is not unit-spaced starting at 0.
        """
        n_steps = save_ts.shape[0]
        expected_ts = torch.arange(n_steps, dtype=save_ts.dtype, device=save_ts.device)
        if not torch.equal(save_ts, expected_ts):
            raise ValueError(
                f"DiscreteMapSolver requires save_ts == [0, 1, ..., t_steps-1], got {save_ts}."
            )

        p = params if params is not None else ode_system.params_to_array()
        p = p.to(dtype=y0.dtype, device=y0.device)

        trajectory = torch.empty((n_steps, *y0.shape), dtype=y0.dtype, device=y0.device)
        trajectory[0] = y0
        state = y0
        for step_idx in range(1, n_steps):
            state = ode_system.step(state, p)
            trajectory[step_idx] = state

        y_result = trajectory.permute(1, 2, 0).contiguous()
        return save_ts, y_result
