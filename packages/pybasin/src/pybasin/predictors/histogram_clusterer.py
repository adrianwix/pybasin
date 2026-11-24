"""Fixed-geometry rectangular-bin assignment for basin stability grouping."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]

from pybasin._device_backend import TArray, mirror_tensor
from pybasin._sklearn_compat import ArrayClusterMixin
from pybasin.utils import DisplayNameMixin

_UNIFORM_EDGE_TOLERANCE_EPS = 4.0
"""Largest deviation ``boundary_mode="arithmetic"`` accepts between an edge ``e_k`` and its
ideal position ``e_0 + k * width``, in machine epsilons of the edges' dtype times the axis's
largest edge magnitude. ``np.linspace``, ``torch.linspace``, ``lower + k * step`` and
collected Julia ranges all place edges within about 1 such unit of their exact positions,
and evaluating ``e_0 + k * width`` in float64 adds about 1 more, so 4 leaves a factor-2
margin. Edges inside this bound make the two boundary modes disagree only for values
within a few ulps of an edge."""


class HistogramClusterer(DisplayNameMixin, ArrayClusterMixin, BaseEstimator):
    """Assign feature rows to a fixed-geometry rectangular histogram bin.

    Implements the histogram grouping of Datseris, Rossi & Wagemakers (2023),
    "Framework for global stability analysis of dynamical systems", *Chaos* 33,
    073151, https://doi.org/10.1063/5.0159675, as realized by Attractors.jl
    v1.38.4 (https://doi.org/10.5281/zenodo.20729175) ``GroupViaHistogram``,
    which labels each feature with ComplexityMeasures.jl v3.9.0 ``encode`` on a
    ``FixedRectangularBinning``, generalized here to non-uniform edges (that
    binning takes one uniform range per axis). The bin semantics follow
    ``encode``: left-closed-right-open ``[a, b)`` bins, ``-1`` for points
    outside the grid, and column-major (``LinearIndices``) bin numbering,
    offset by one to start at ``0``. A closely related classical procedure is the sorting algorithm of
    Hartigan (1975), *Clustering Algorithms*, Wiley, §3.5.

    Each feature axis is partitioned by a caller-supplied, fixed sequence of bin
    edges that never depends on the data. A row's label is the zero-based
    linear index of the bin containing it, first-axis-fastest
    (``strides_[0] = 1``, ``strides_[d] = prod(n_bins_[:d])``). A row that
    falls outside any axis's edges, or contains ``NaN``/``inf`` on any axis,
    gets label ``-1``.

    There is no fit phase: the bin geometry is a pure function of ``bin_edges``,
    so it stays identical across repeated :meth:`fit_predict` calls -- required
    for a continuation sweep, where bins must remain comparable across every
    parameter group.

    The edges are in the units of the features this grouper receives, so the
    features must not be rescaled with statistics fitted to the data, and the
    column set must not change between calls. The class declares
    ``requires_fixed_feature_geometry = True`` (see
    :class:`~pybasin.protocols.FixedFeatureGeometryPredictor`):
    ``BasinStabilityEstimator`` then uses no feature selector by default and
    rejects an explicit ``feature_selector`` or a feature extractor whose
    ``rescales_features`` is ``True`` (for example
    ``DefaultFeatureExtractor(normalize=True)``). When no feature extractor is
    passed, the estimator uses ``DefaultFeatureExtractor(normalize=False)``.

    Example:

    ```python
    import numpy as np

    from pybasin.predictors import HistogramClusterer

    grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0]])
    X = np.array([[0.5, 0.5], [1.5, 0.5], [0.5, 2.5], [1.0, 1.0], [2.0, 0.5]])
    grouper.fit_predict(X)  # array([ 0,  1,  4,  3, -1])
    grouper.n_bins_  # (2, 3)
    grouper.strides_  # (1, 2)
    ```

    :ivar n_bins_: Bins per axis, set by :meth:`fit_predict`.
    :ivar strides_: Linear-index stride per axis, set by :meth:`fit_predict`.
    :ivar resolved_params_: Constructor parameters as plain Python values, set
        by :meth:`fit_predict`.
    """

    requires_fixed_feature_geometry: ClassVar[bool] = True

    def __init__(
        self,
        bin_edges: Sequence[ArrayLike],
        *,
        feature_names: Sequence[str] | None = None,
        boundary_mode: Literal["searchsorted", "arithmetic"] = "searchsorted",
    ):
        """
        :param bin_edges: One ascending, finite, duplicate-free sequence of edge
            values per feature axis (``m_d + 1`` edges give ``m_d`` bins on axis
            ``d``, left-closed-right-open ``[a, b)``). This is fixed geometry:
            the same edges are reused, unmodified, across every
            :meth:`fit_predict` call -- never derived from ``X``.
        :param feature_names: Expected feature-column order. When set,
            :meth:`set_feature_names` requires an exact ordered match, since a
            reordered or dropped column would silently change what each
            histogram axis measures.
        :param boundary_mode: ``"searchsorted"`` (default) locates each point's
            bin via a per-axis binary search over that axis's edges, which is
            correct for arbitrary, non-uniform edges. On uniform edges it is
            ComplexityMeasures' ``precise=true`` lookup (``searchsortedlast``). ``"arithmetic"``
            computes ``floor((x - e_0) / width)`` and requires equally spaced
            edges (validated at :meth:`fit_predict` time). ``width`` is
            ``(e_m - e_0) / m`` evaluated exactly and rounded once to float64,
            and a row is out of range exactly when that index is outside
            ``[0, m)``. This is ComplexityMeasures' ``precise=false`` lookup,
            which uses ``step(range)`` as the width, so labels are identical for
            any Julia range whose ``step`` equals this ``width``. Julia's
            ``range(lo, hi; length=m + 1)`` can round its step one ulp
            differently when ``lo``/``hi`` are decimal literals. The arithmetic
            lookup can place a value within a few ulps of an edge, including
            ``e_m``, in a neighbouring bin compared with ``"searchsorted"``.
        """
        self.bin_edges = bin_edges
        self.feature_names = feature_names
        self.boundary_mode = boundary_mode

    def set_feature_names(self, feature_names: list[str]) -> None:
        """Validate that incoming feature columns exactly match construction order.

        :param feature_names: Feature names for the columns about to be passed
            to :meth:`fit_predict`, in column order.
        :raises ValueError: If ``feature_names`` was configured at construction
            and does not match ``feature_names`` exactly, in the same order.
        """
        if self.feature_names is not None and list(feature_names) != list(self.feature_names):
            raise ValueError(
                f"HistogramClusterer.feature_names={list(self.feature_names)!r} does not "
                f"match the incoming column order {list(feature_names)!r}. Bin edges are "
                "fixed per axis position, so reordering or dropping a column would "
                "silently change what each histogram axis measures."
            )

    def fit_predict(self, X: TArray, y: Any = None) -> TArray:
        """Assign each row of ``X`` to a bin's zero-based linear index, or ``-1``.

        :param X: Feature array of shape ``(n_samples, n_features)``, with
            ``n_features == len(bin_edges)``.
        :param y: Ignored (present for sklearn API compatibility).
        :return: ``int64`` labels of shape ``(n_samples,)``, mirroring ``X``'s
            concrete type and device.
        :raises ValueError: If ``X`` isn't 2D, ``bin_edges`` is empty, its
            length doesn't match ``X``'s column count, any axis's edges aren't
            1D, have fewer than 2 entries, aren't strictly ascending, contain
            non-finite values, aren't uniformly spaced under
            ``boundary_mode="arithmetic"``, or the total bin count doesn't fit a
            signed 64-bit label.
        """
        x_t = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.asarray(X))  # type: ignore[arg-type]
        if x_t.ndim != 2:
            raise ValueError(
                "HistogramClusterer.fit_predict expects a 2D (n_samples, n_features) "
                f"array, got shape {tuple(x_t.shape)}."
            )

        edges, widths = self._prepared_edges(x_t.dtype, x_t.device)
        n_features = len(edges)
        if x_t.shape[1] != n_features:
            raise ValueError(
                f"X has {x_t.shape[1]} feature columns but bin_edges defines {n_features} axes."
            )

        n_bins = [int(e.numel()) - 1 for e in edges]
        _validate_label_capacity(n_bins)
        strides = _strides_from_n_bins(n_bins)

        n_samples = x_t.shape[0]
        if n_samples == 0:
            labels_t = torch.empty(0, dtype=torch.int64, device=x_t.device)
        else:
            labels_t = self._assign(x_t, edges, widths, n_bins, strides)

        self.n_bins_ = tuple(n_bins)
        self.strides_ = tuple(strides)
        self.resolved_params_ = self._canonical_parameters()

        return mirror_tensor(labels_t, like=X)

    def _assign(
        self,
        x_t: torch.Tensor,
        edges: list[torch.Tensor],
        widths: list[float],
        n_bins: list[int],
        strides: list[int],
    ) -> torch.Tensor:
        device = x_t.device
        n_samples, n_features = x_t.shape

        per_axis_index = torch.empty((n_samples, n_features), dtype=torch.int64, device=device)
        inside = torch.empty((n_samples, n_features), dtype=torch.bool, device=device)

        for d, e in enumerate(edges):
            col = x_t[:, d].to(e.dtype)
            finite = torch.isfinite(col)

            if self.boundary_mode == "searchsorted":
                idx = torch.searchsorted(e, col.contiguous(), side="right") - 1
            else:
                # Dividing by a device tensor, not a Python float: CUDA turns division
                # by a host scalar into multiplication by its reciprocal, which rounds
                # differently from IEEE division and moves values near an edge.
                width_t = torch.tensor(widths[d], dtype=e.dtype, device=device)
                quotient = torch.floor((col - e[0]) / width_t)
                # Clamping keeps the float-to-int64 cast defined for non-finite and
                # huge quotients; every clamped value is out of range either way.
                quotient = torch.where(finite, quotient, torch.full_like(quotient, -1.0))
                idx = quotient.clamp(-1, n_bins[d]).to(torch.int64)

            per_axis_index[:, d] = idx
            # The range test is on the index alone (Julia's `checkbounds`), so an
            # index of n_bins[d] is masked here and never spills into the next
            # axis's stride.
            inside[:, d] = finite & (idx >= 0) & (idx < n_bins[d])

        strides_t = torch.tensor(strides, dtype=torch.int64, device=device)
        labels_t = (per_axis_index * strides_t).sum(dim=1)
        all_inside = inside.all(dim=1)
        return torch.where(all_inside, labels_t, torch.full_like(labels_t, -1))

    def _prepared_edges(
        self, x_dtype: torch.dtype, device: torch.device
    ) -> tuple[list[torch.Tensor], list[float]]:
        """Validate the edges on the host; return them on ``device`` with each axis's exact width."""
        if len(self.bin_edges) == 0:
            raise ValueError("HistogramClusterer requires at least one bin_edges axis.")

        raw_edges = [torch.as_tensor(np.asarray(edge)) for edge in self.bin_edges]
        for axis, raw in enumerate(raw_edges):
            if raw.ndim != 1:
                raise ValueError(f"bin_edges[{axis}] must be 1D, got shape {tuple(raw.shape)}.")

        compute_dtype = x_dtype
        for raw in raw_edges:
            compute_dtype = torch.promote_types(compute_dtype, raw.dtype)
        if self.boundary_mode == "arithmetic" and not compute_dtype.is_floating_point:
            compute_dtype = torch.float64

        edges: list[torch.Tensor] = []
        widths: list[float] = []
        for axis, raw in enumerate(raw_edges):
            e = raw.to(dtype=compute_dtype)
            if e.numel() < 2:
                raise ValueError(
                    f"bin_edges[{axis}] must have at least 2 entries (m+1 edges for "
                    f"m>=1 bins), got {e.numel()}."
                )
            if not bool(torch.isfinite(e).all()):
                raise ValueError(f"bin_edges[{axis}] must be finite, got {_edge_values(e)}.")
            if not bool(torch.all(e[1:] > e[:-1])):
                raise ValueError(
                    f"bin_edges[{axis}] must be strictly ascending with no duplicates, "
                    f"got {_edge_values(e)}."
                )
            width = _exact_width(e)
            if self.boundary_mode == "arithmetic":
                _check_uniform(e, raw.dtype, width, axis)
            widths.append(width)
            edges.append(e.to(device=device))
        return edges, widths

    def _canonical_parameters(self) -> dict[str, Any]:
        return {
            "bin_edges": [np.asarray(edge).tolist() for edge in self.bin_edges],
            "feature_names": (list(self.feature_names) if self.feature_names is not None else None),
            "boundary_mode": self.boundary_mode,
        }


def _edge_values(e: torch.Tensor) -> list[float]:
    """Host list of edge values for an error message (never on a hot path)."""
    return e.detach().cpu().numpy().tolist()


def _exact_width(e: torch.Tensor) -> float:
    """``(e[-1] - e[0]) / (len(e) - 1)`` computed exactly and rounded once to float64."""
    lower = Fraction(e[0].item())
    upper = Fraction(e[-1].item())
    return float((upper - lower) / (e.numel() - 1))


def _check_uniform(e: torch.Tensor, raw_dtype: torch.dtype, width: float, axis: int) -> None:
    """Raise unless every edge lies within :data:`_UNIFORM_EDGE_TOLERANCE_EPS` of ``e_0 + k * width``."""
    e64 = e.to(torch.float64)
    k = torch.arange(e.numel(), dtype=torch.float64)
    deviation = float((e64 - (e64[0] + k * width)).abs().max().item())
    eps_dtype = raw_dtype if raw_dtype.is_floating_point else torch.float64
    scale = max(abs(float(e64[0].item())), abs(float(e64[-1].item())))
    tolerance = _UNIFORM_EDGE_TOLERANCE_EPS * torch.finfo(eps_dtype).eps * scale
    if deviation > tolerance:
        raise ValueError(
            "boundary_mode='arithmetic' requires equally spaced edges; "
            f"bin_edges[{axis}] deviates from uniform spacing by {deviation!r}, more than "
            f"the allowed {tolerance!r}."
        )


def _strides_from_n_bins(n_bins: Sequence[int]) -> list[int]:
    strides = [1] * len(n_bins)
    for d in range(1, len(n_bins)):
        strides[d] = strides[d - 1] * n_bins[d - 1]
    return strides


def _validate_label_capacity(n_bins: Sequence[int]) -> None:
    total_bins = math.prod(n_bins)
    if total_bins > int(np.iinfo(np.int64).max):
        raise ValueError(
            f"Total bin count {total_bins} (n_bins={list(n_bins)}) does not fit a "
            "signed 64-bit label."
        )
