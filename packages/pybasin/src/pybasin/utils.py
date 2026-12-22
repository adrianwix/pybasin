import ast
import inspect
import os
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from json import JSONEncoder
from pathlib import Path
from textwrap import dedent
from typing import Any, ClassVar, cast

import numpy as np
import torch

from pybasin.constants import DEFAULT_STEADY_FRACTION
from pybasin.protocols import DYNAMICS_METHOD, FeatureSelectorProtocol, TimeDomain
from pybasin.regions import BallRegion, BoxRegion, Region, SphereSurfaceRegion
from pybasin.solution import Solution


def describe_region(region: Region) -> str:
    """Human-readable geometric description of a region, for result metadata/logging.

    :param region: A ``BoxRegion``, ``BallRegion``, ``SphereSurfaceRegion``, or any other
        ``Region``-conforming object.
    :return: ``"[a, b] X [c, d] X ..."`` for a box, ``"Ball(center=..., radius=...)"`` for
        a ball, ``"SphereSurface(center=..., radius=...)"`` for a sphere surface, or
        ``repr(region)`` for anything else.
    """
    if isinstance(region, BoxRegion):
        min_values = cast(list[float], region.min.tolist())  # pyright: ignore[reportUnknownMemberType]
        max_values = cast(list[float], region.max.tolist())  # pyright: ignore[reportUnknownMemberType]
        return " X ".join(f"[{lo}, {hi}]" for lo, hi in zip(min_values, max_values, strict=True))
    if isinstance(region, BallRegion):
        center = cast(list[float], region.center.tolist())  # pyright: ignore[reportUnknownMemberType]
        return f"Ball(center={center}, radius={region.radius})"
    if isinstance(region, SphereSurfaceRegion):
        center = cast(list[float], region.center.tolist())  # pyright: ignore[reportUnknownMemberType]
        return f"SphereSurface(center={center}, radius={region.radius})"
    return repr(region)


def set_seed(seed: int) -> None:
    """
    Set the random seed globally for reproducible experiments.

    Covers PyTorch (CPU and CUDA), NumPy, and Python's built-in random module,
    which together seed all stochastic components in the pipeline (sampling,
    feature extraction, HDBSCAN clustering, etc.).

    :param seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # type: ignore[no-untyped-call]
    torch.cuda.manual_seed_all(seed)


class DisplayNameMixin:
    """Mixin that provides a computed display_name property from the class name."""

    @property
    def display_name(self) -> str:
        """Human-readable name derived from class name (e.g., 'TorchDiffEqSolver' -> 'Torch Diff Eq Solver')."""
        class_name = self.__class__.__name__
        spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", class_name)
        spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
        return spaced


class AutoGetStrMixin:
    """Mixin that auto-generates a string representation from the source of the method
    that defines the dynamics: ``ode()`` for continuous-time systems, ``step()`` for
    discrete maps (see ``pybasin.protocols.DYNAMICS_METHOD``).

    Requires the class to have ``time_domain``, ``params`` and that method.
    """

    params: Any
    time_domain: ClassVar[TimeDomain]

    def get_str(self) -> str:
        """Return a string representation of the system for caching and display.

        By default, auto-generates from the source code of the method that defines the
        dynamics (with docstrings stripped). Override this method to provide a custom
        representation, and extend it when a constructor argument changes the dynamics.

        :return: A human-readable description of the system and its parameters.
        """
        return self._auto_get_str()

    def _auto_get_str(self) -> str:
        """Auto-generate string representation from the dynamics method's source code."""
        try:
            dynamics = getattr(self, DYNAMICS_METHOD[self.time_domain])
            source = dedent(inspect.getsource(dynamics))
            tree = ast.parse(source)
            func_def = tree.body[0]
            if isinstance(func_def, ast.FunctionDef) and ast.get_docstring(func_def):
                func_def.body = func_def.body[1:]
            return f"{self.__class__.__name__}:\n{ast.unparse(tree)}"
        except (OSError, TypeError, SyntaxError):
            if isinstance(self.params, dict):
                params_dict = cast(dict[str, Any], self.params)  # pyright: ignore[reportUnknownMemberType]
                params_str = ", ".join(f"{k}={v}" for k, v in params_dict.items())
            else:
                params_str = ""
            return f"{self.__class__.__name__}({params_str})"


def time_execution[**P, R](
    script_name: str, func: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> R:
    start_time = time.time()  # Record the start time
    result = func(*args, **kwargs)  # Execute the function
    end_time = time.time()  # Record the end time
    elapsed_time = end_time - start_time  # Calculate the elapsed time

    # Get the current time and date in a human-readable format
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Write the elapsed time and current time to a file
    with open("execution_time.txt", "a") as f:
        f.write(f"{current_time} - {script_name}: {elapsed_time} seconds\n")

    return result


def generate_filename(name: str, file_extension: str):
    """
    Generates a unique filename using either a timestamp or a UUID.
    """
    date = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{date}_{name}.{file_extension}"


_PROJECT_ROOT_MARKERS: tuple[str, ...] = ("pyproject.toml", ".git")


def find_project_root(start: str | None = None) -> str:
    """
    Walk up from *start* (default: cwd) until a marker file is found.

    Markers checked: ``pyproject.toml``, ``.git``.

    :param start: Directory to start searching from. Defaults to ``os.getcwd()``.
    :return: Absolute path to the project root directory.
    :raises FileNotFoundError: If no marker is found before reaching the filesystem root.
    """
    current = os.path.abspath(start or os.getcwd())
    while True:
        if any(os.path.exists(os.path.join(current, m)) for m in _PROJECT_ROOT_MARKERS):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            raise FileNotFoundError(
                f"Could not find project root (looked for {_PROJECT_ROOT_MARKERS})"
            )
        current = parent


def resolve_cache_dir(cache_dir: str) -> str:
    """
    Resolve a cache directory path and ensure it exists.

    Relative paths are resolved from the project root (found via marker-file detection).
    Absolute paths are used as-is.

    :param cache_dir: Relative or absolute path to the cache directory.
    :return: Absolute path to the cache directory (created if needed).
    """
    if os.path.isabs(cache_dir):
        full_path = cache_dir
    else:
        full_path = os.path.join(find_project_root(), cache_dir)
    os.makedirs(full_path, exist_ok=True)
    return full_path


def _get_caller_dir() -> str:
    """
    Inspects the call stack to determine the directory of the calling script
    that is outside the pybasin module. This implementation iterates over the
    stack frames and returns the first frame whose __file__ is not within the
    pybasin package directory or the Python standard library.
    """
    # Get the absolute directory of the current (pybasin) module.
    library_dir = os.path.abspath(os.path.dirname(__file__))

    # Get standard library paths to exclude them
    stdlib_paths = {os.path.dirname(os.__file__)}
    if hasattr(sys, "base_prefix"):
        stdlib_paths.add(sys.base_prefix)
    if hasattr(sys, "prefix"):
        stdlib_paths.add(sys.prefix)

    for frame in inspect.stack():
        caller_file = frame.frame.f_globals.get("__file__")
        if caller_file:
            abs_caller_file = os.path.abspath(caller_file)
            if not abs_caller_file.startswith(library_dir):
                is_stdlib = any(
                    abs_caller_file.startswith(stdlib_path) for stdlib_path in stdlib_paths
                )
                if not is_stdlib:
                    return os.path.dirname(abs_caller_file)

    return os.getcwd()


def resolve_folder(output_dir: str | Path) -> Path:
    """
    Resolve an output directory path relative to the caller's directory and ensure it exists.

    :param output_dir: Directory path (relative to calling script, or absolute).
    :return: Resolved absolute path.
    """
    base_dir = Path(_get_caller_dir())
    full_folder = base_dir / output_dir
    full_folder.mkdir(parents=True, exist_ok=True)
    return full_folder


class NumpyEncoder(JSONEncoder):
    def default(self, o: Any) -> Any:  # type: ignore[override]
        if isinstance(o, np.ndarray):
            return o.tolist()  # type: ignore[return-value]
        if isinstance(o, np.integer):
            return int(o)  # type: ignore[arg-type]
        if isinstance(o, np.floating):
            return float(o)  # type: ignore[arg-type]
        if isinstance(o, Solution):
            return {
                "initial_condition": o.initial_condition.tolist(),  # type: ignore[misc]
                "time": o.time.tolist(),  # type: ignore[misc]
                "y": o.y.tolist(),  # type: ignore[misc]
                "features": o.features.tolist() if o.features is not None else None,  # type: ignore[misc]
                "labels": o.labels.tolist() if o.labels is not None else None,  # type: ignore[misc]
            }
        return super().default(o)


def get_feature_names(selector: FeatureSelectorProtocol, original_names: list[str]) -> list[str]:
    """Get feature names after applying a feature selector.

    :param selector: Fitted feature selector satisfying :class:`FeatureSelectorProtocol`.
    :param original_names: List of original feature names before filtering.
    :return: List of feature names that passed the selector's filter.
    """
    mask = selector.get_support(indices=False)
    return [name for name, keep in zip(original_names, mask, strict=True) if keep]


@dataclass
class OrbitData:
    """Data structure for orbit diagram plotting.

    Stores peak amplitude information from steady-state trajectories,
    organized by degree of freedom (DOF). For period-N orbits, trajectories
    will have N distinct peak amplitude levels.

    :ivar peak_values: Peak amplitudes for each DOF. Shape (B, D, max_peaks) where
        D is number of DOFs. Padded with NaN for trajectories with fewer peaks.
    :ivar peak_counts: Number of peaks per trajectory per DOF. Shape (B, D).
    :ivar dof_indices: Which state indices were analyzed.
    :ivar time_steady: Time threshold used for steady-state filtering.
    """

    peak_values: torch.Tensor
    peak_counts: torch.Tensor
    dof_indices: list[int]
    time_steady: float


def find_peak_mask(x: torch.Tensor, n: int = 1) -> torch.Tensor:
    """Find local maxima with strict inequality.

    A point is a peak if it is strictly greater than all neighbors in a window
    of size 2n+1. Edge points (first n and last n) are excluded.

    .. note::
        This matches ``scipy.signal.argrelmax`` behavior (strict inequality),
        not ``scipy.signal.find_peaks`` which also handles flat plateaus by
        returning their middle index. Flat plateaus return no peaks here.

    :param x: Input tensor of shape (B, S, N) where B=batch, S=states, N=time.
    :param n: Support on each side (window size = 2n+1).
    :return: Boolean mask of shape (B, S, N) indicating peak positions.
    """
    batch_size, n_states, length = x.shape

    if 2 * n >= length:
        return torch.zeros(batch_size, n_states, length, dtype=torch.bool, device=x.device)

    window_size = 2 * n + 1
    unfolded = x.unfold(dimension=-1, size=window_size, step=1)

    center = unfolded[..., n]
    left_neighbors = unfolded[..., :n]
    right_neighbors = unfolded[..., n + 1 :]

    left_max = left_neighbors.max(dim=-1).values
    right_max = right_neighbors.max(dim=-1).values

    is_peak_interior = (center > left_max) & (center > right_max)

    result = torch.zeros(batch_size, n_states, length, dtype=torch.bool, device=x.device)
    result[..., n : length - n] = is_peak_interior

    return result


def extract_peak_values(x: torch.Tensor, n: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract peak amplitude values for orbit diagrams.

    Returns the y-values at detected peaks, useful for visualizing period-N orbits
    where N distinct amplitude levels indicate period-N behavior.

    :param x: Input tensor of shape (B, S, N) where B=batch, S=states, N=time.
    :param n: Support on each side for peak detection (window size = 2n+1).
    :return: Tuple of ``peak_values`` with shape ``(B, S, max_peaks)`` and
        ``peak_counts`` with shape ``(B, S)``. Peak values are padded with NaN
        when trajectories have fewer peaks than the batch maximum.
    """
    batch_size, n_states, _length = x.shape
    mask = find_peak_mask(x, n)

    peak_counts = mask.sum(dim=-1)
    max_peaks = int(peak_counts.max().item()) if peak_counts.numel() > 0 else 0

    if max_peaks == 0:
        return (
            torch.zeros(batch_size, n_states, 0, dtype=x.dtype, device=x.device),
            peak_counts,
        )

    peak_values = torch.full(
        (batch_size, n_states, max_peaks), float("nan"), dtype=x.dtype, device=x.device
    )

    indices = mask.nonzero(as_tuple=False)
    if indices.numel() == 0:
        return peak_values, peak_counts

    positions = mask.long().cumsum(dim=-1) - 1
    pos_flat = positions[indices[:, 0], indices[:, 1], indices[:, 2]]

    peak_values[indices[:, 0], indices[:, 1], pos_flat] = x[
        indices[:, 0], indices[:, 1], indices[:, 2]
    ]

    return peak_values, peak_counts


def extract_orbit_data(
    t: torch.Tensor,
    y: torch.Tensor,
    dof: list[int],
    time_steady: float | None = None,
    peak_support: int = 1,
) -> OrbitData:
    """Extract orbit data from trajectories for orbit diagram plotting.

        Analyzes steady-state portion of trajectories to find peak amplitudes.
        For period-N orbits, each trajectory will have N distinct peak amplitude
        levels per oscillation cycle.

        :param t: Time points tensor of shape (N,).
        :param y: Trajectory tensor of shape (B, S, N) where B=batch, S=states, N=timesteps.
        :param dof: List of state indices (degrees of freedom) to analyze.
        :param time_steady: Time threshold for steady-state. Points with t >= time_steady
            are considered steady-state. If None, uses 85% of the time span.
    :param peak_support: Support for peak detection (window size = 2*peak_support+1).
        :return: OrbitData containing peak amplitudes and counts per trajectory.
    """
    if time_steady is None:
        t_min = float(t[0].item())
        t_max = float(t[-1].item())
        time_steady = t_min + DEFAULT_STEADY_FRACTION * (t_max - t_min)

    steady_mask = t >= time_steady
    t_steady = t[steady_mask]
    y_steady = y[..., steady_mask]

    if len(t_steady) == 0:
        n_batch = y.shape[0]
        n_dof = len(dof)
        return OrbitData(
            peak_values=torch.zeros(n_batch, n_dof, 0, dtype=y.dtype, device=y.device),
            peak_counts=torch.zeros(n_batch, n_dof, dtype=torch.long, device=y.device),
            dof_indices=dof,
            time_steady=time_steady,
        )

    y_dof = y_steady[:, dof, :]

    peak_values, peak_counts = extract_peak_values(y_dof, n=peak_support)

    return OrbitData(
        peak_values=peak_values,
        peak_counts=peak_counts.long(),
        dof_indices=dof,
        time_steady=time_steady,
    )
