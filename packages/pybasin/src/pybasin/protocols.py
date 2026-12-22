"""Protocol definitions for ODE systems and solvers.

This module defines Protocol classes that provide structural typing for
the common interfaces shared by different implementations (e.g., ODESystem
and JaxODESystem, Solver and JaxSolver).

Using Protocol allows type checkers to accept any class that implements
the required methods, without requiring explicit inheritance.
"""

from typing import Any, ClassVar, Literal, Protocol, Self, runtime_checkable

import numpy as np
import torch

from pybasin.constants import DEFAULT_CACHE_DIR, UNSET

type TimeDomain = Literal["continuous", "discrete"]
"""How a system advances in time: ``"continuous"`` systems define a right-hand side
``ode(t, y, p)`` and are integrated; ``"discrete"`` systems define a map ``step(y, p)``
and are iterated."""

DYNAMICS_METHOD: dict[TimeDomain, str] = {"continuous": "ode", "discrete": "step"}
"""Name of the method that defines a system's dynamics, per time domain."""


@runtime_checkable
class SklearnClassifier(Protocol):
    """Protocol for sklearn-compatible classifiers.

    Any class with ``fit()`` and ``predict()`` methods satisfies this protocol.
    Used for type narrowing in BSE when ``is_classifier()`` returns True.
    """

    def fit(self, X: np.ndarray | torch.Tensor, y: Any) -> Any: ...
    def predict(self, X: np.ndarray | torch.Tensor) -> np.ndarray: ...


@runtime_checkable
class SklearnClusterer(Protocol):
    """Protocol for sklearn-compatible clusterers.

    Any class with ``fit_predict()`` satisfies this protocol.
    Used for type narrowing in BSE when ``is_clusterer()`` returns True.
    """

    def fit_predict(self, X: np.ndarray | torch.Tensor, y: Any = None) -> np.ndarray: ...


@runtime_checkable
class FeatureSelectorProtocol(Protocol):
    """Protocol for feature selectors used by ``BasinStabilityEstimator``.

    Selectors consume and return ``torch.Tensor`` objects. ``get_support()``
    returns a NumPy array used for feature-name tracking.
    """

    tensor_native: ClassVar[Literal[True]]

    def fit(self, X: torch.Tensor, y: Any = None) -> Self: ...
    def fit_transform(self, X: torch.Tensor, y: Any = None) -> torch.Tensor: ...
    def transform(self, X: torch.Tensor) -> torch.Tensor: ...
    def get_support(self, indices: bool = False) -> np.ndarray: ...


@runtime_checkable
class SklearnFeatureSelectorProtocol(Protocol):
    """NumPy selector interface consumed by ``SklearnFeatureSelectorAdapter``."""

    def fit(self, X: np.ndarray, y: Any = None) -> Any: ...
    def get_support(self, indices: bool = False) -> np.ndarray: ...


@runtime_checkable
class FeatureNameAware(Protocol):
    """Protocol for predictors that accept feature names.

    Predictors like ``HDBSCANClusterer`` and ``DynamicalSystemClusterer``
    use feature names for domain-specific logic.
    """

    def set_feature_names(self, feature_names: list[str]) -> None: ...


@runtime_checkable
class FixedFeatureGeometryPredictor(Protocol):
    """Protocol for predictors whose decisions are tied to fixed feature coordinates.

    Such a predictor (e.g. ``HistogramClusterer``, whose bin edges are given in the
    units of specific feature columns) declares ``requires_fixed_feature_geometry =
    True`` as a class variable. ``BasinStabilityEstimator`` then uses no feature
    selector unless one is passed, rejects an explicitly passed selector, and
    rejects a feature extractor whose ``rescales_features`` is ``True``, because
    either would change what each feature column measures from run to run.
    """

    requires_fixed_feature_geometry: ClassVar[bool]


@runtime_checkable
class ODESystemProtocol(Protocol):
    """Protocol defining the common interface for dynamical systems.

    Implementations: ODESystem (PyTorch), JaxODESystem (JAX) and NumpyODESystem (NumPy)
    for continuous-time systems, DiscreteMapSystem (PyTorch) for discrete maps.

    The implementations satisfy this protocol via structural typing (no explicit
    inheritance needed). This allows generic code to work with any of them.

    :ivar params: Parameter dictionary for the system.
    :ivar time_domain: ``"continuous"`` or ``"discrete"``. A solver only accepts systems
        of its own ``time_domain``.
    """

    params: Any
    time_domain: ClassVar[TimeDomain]

    def to(self, device: Any) -> "ODESystemProtocol":
        """Move the ODE system to the specified device.

        For PyTorch-based systems, this moves the module to the device.
        For JAX systems, this is a no-op (returns self).

        :param device: The target device.
        :return: The ODE system on the target device.
        """
        ...

    def get_str(self) -> str:
        """
        Returns a string representation of the system with its parameters.

        Used for caching and logging purposes. It must change whenever the dynamics change:
        it includes the source of the method that defines them (``ode`` or ``step``) and
        any constructor setting that the dynamics depend on.

        :return: A human-readable description of the ODE system and its parameters.
        """
        ...

    def params_to_array(self) -> Any:
        """
        Convert parameter dictionary to a flat array.

        Values are ordered by the TypedDict field declaration order.

        :return: Flat array of shape ``(n_params,)``.
        """
        ...


@runtime_checkable
class SolverProtocol(Protocol):
    """Protocol defining the common interface for ODE solvers.

    Two implementations exist: Solver (PyTorch-based) and JaxSolver (JAX-based).
    Structural typing allows both to satisfy this protocol without explicit inheritance,
    though classes may inherit from it to declare conformance explicitly.

    :ivar device: Device for output tensors.
    :ivar time_domain: ``"continuous"`` or ``"discrete"``. :meth:`integrate` raises
        ``TypeError`` for a system of the other time domain.
    """

    device: torch.device
    time_domain: ClassVar[TimeDomain]

    @property
    def refinable_save_grid(self) -> bool:
        """Whether :meth:`clone` can refine the save grid (``t_steps_factor`` other than 1).

        ``False`` when the saved time points are fixed: the integer iterates of a discrete
        map, or a save grid passed to the backend at construction.
        """
        ...

    def __init__(
        self,
        t_span: tuple[float, float] = (0, 1000),
        t_steps: int = 1000,
        device: str | None = None,
        method: Any = None,
        rtol: float = 1e-8,
        atol: float = 1e-6,
        cache_dir: str | None = DEFAULT_CACHE_DIR,  # type: ignore[assignment]
        t_eval: tuple[float, float] | None = None,
    ) -> None:
        """Initialize the solver with integration parameters.

        :param t_span: Tuple (t_start, t_end) defining the integration interval.
        :param t_steps: Number of evaluation points in the save region.
        :param device: Device to use ('cuda', 'cpu', 'gpu', or None for auto-detect).
        :param method: Integration method (solver-specific).
        :param rtol: Relative tolerance (used by adaptive-step methods only).
        :param atol: Absolute tolerance (used by adaptive-step methods only).
        :param cache_dir: Directory for caching integration results. Relative paths are
            resolved from the project root. ``None`` disables caching.
        :param t_eval: Optional save region ``(save_start, save_end)``. Only time points
            in this range are stored. Must be contained within ``t_span``. If ``None``,
            defaults to ``t_span`` (save all points).
        """
        ...

    def integrate(
        self, ode_system: ODESystemProtocol, y0: torch.Tensor, params: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Solve the system and return the evaluation time points and solution.

        :param ode_system: A system whose ``time_domain`` equals this solver's.
        :param y0: Initial conditions with shape (batch, n_dims).
        :param params: Optional parameter array. When ``None``, the solver calls
            ``ode_system.params_to_array()`` to obtain the default parameters.
        :return: Tuple (t_eval, y_values) where y_values has shape (t_steps, batch, n_dims).
        :raises TypeError: If ``ode_system.time_domain`` differs from the solver's.
        """
        ...

    def clone(
        self,
        *,
        device: str | None = None,
        t_steps_factor: int = 1,
        cache_dir: str | None | object = UNSET,
    ) -> "SolverProtocol":
        """
        Create a copy of this solver, optionally overriding device, resolution, or caching.

        :param device: Target device ('cpu', 'cuda', 'gpu'). If None, keeps the current device.
        :param t_steps_factor: Multiply the number of evaluation points in the same save
            window by this factor (e.g. 10 for smoother plotting). Defaults to 1 (no change).
        :param cache_dir: Override cache directory. Pass ``None`` to disable caching.
            If not provided, keeps the current setting.
        :return: New solver instance.
        :raises ValueError: If ``t_steps_factor`` is not 1 and ``refinable_save_grid`` is
            ``False``.
        """
        ...


def check_time_domain(solver: SolverProtocol, system: ODESystemProtocol) -> None:
    """Raise if ``solver`` cannot advance ``system`` in time.

    :param solver: The solver about to integrate or iterate ``system``.
    :param system: The system to advance.
    :raises TypeError: If the two declare different ``time_domain`` values.
    """
    if system.time_domain != solver.time_domain:
        raise TypeError(
            f"{type(solver).__name__} advances {solver.time_domain}-time systems, but "
            f"{type(system).__name__} is a {system.time_domain}-time system. Use a solver "
            f"whose time_domain is {system.time_domain!r}."
        )
