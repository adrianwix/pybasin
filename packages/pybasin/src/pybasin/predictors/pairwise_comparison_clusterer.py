"""Nearest-leader sequential clustering (pybasin's port of Attractors.jl's ``GroupViaPairwiseComparison``)."""

import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import torch
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]
from torch import Tensor

from pybasin._device_backend import TArray, mirror_tensor
from pybasin._sklearn_compat import ArrayClusterMixin
from pybasin.utils import DisplayNameMixin

Metric = Literal["minkowski"] | Callable[[Tensor, Tensor], Tensor]


_DIRECT_DISTANCES = "donot_use_mm_for_euclid_dist"
"""``torch.cdist`` compute mode for every distance in this module.

The default mode switches to ``sqrt(|a|^2 + |b|^2 - 2 a.b)`` once either side has more than
25 rows. That form cancels catastrophically for nearby points (a float32 distance of
``1.7e-4`` comes out as ``0``) and rounds differently from the direct difference, so labels
near ``threshold`` would depend on how many rows and representatives one batched call covers.
"""


def hausdorff_metric(a: Tensor, b: Tensor) -> Tensor:
    """Hausdorff distance between two point sets, for matrix-valued (trajectory) features.

    The ground metric between points is Euclidean, matching Julia's ``Hausdorff()`` from
    StateSpaceSets.jl, and is computed from the coordinate differences directly.

    :param a: Point set of shape ``(M, D)``.
    :param b: Point set of shape ``(N, D)``, ``D`` matching ``a``.
    :return: Scalar 0-dimensional tensor: the Hausdorff distance between ``a`` and ``b``,
        ``max(max_i min_j d(a_i, b_j), max_j min_i d(a_i, b_j))``.
    """
    d = torch.cdist(a, b, compute_mode=_DIRECT_DISTANCES)
    return torch.maximum(d.amin(dim=1).amax(), d.amin(dim=0).amax())


def _rescale_columns_01(X: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Min-max rescale each column of ``X`` into ``[0, 1]``; constant columns become ``0``.

    :param X: Feature matrix of shape ``(n_samples, n_features)``.
    :return: ``(X_scaled, column_min, column_range)`` where ``column_range`` has already
        had zero entries replaced by ``1`` (the denominator actually used), so
        ``X_scaled == (X - column_min) / column_range`` exactly.
    """
    column_min = X.amin(dim=0)
    column_max = X.amax(dim=0)
    column_range = column_max - column_min
    safe_range = torch.where(column_range == 0, torch.ones_like(column_range), column_range)
    X_scaled = (X - column_min) / safe_range
    return X_scaled, column_min, safe_range


Distances = Callable[[Tensor, Tensor], Tensor]
"""``distances(samples, representatives) -> (n_samples, n_representatives)`` matrix."""

_BLOCK_ROWS_CPU = 8192
"""Rows per block on the CPU. Each block costs a few dozen tensor operations, and each new
group ``O(block rows)`` work for the rest of its block; on 100,000 two-feature rows, blocks
of 8192 rows were fastest, and larger ones were slower as the per-row vectors left the
cache."""

_BLOCK_ROWS_ACCELERATOR = 65536
"""Rows per block on other devices, where each block costs a host synchronization and the
per-group work runs in parallel."""

_MINKOWSKI_PAIRS_PER_CALL = 1 << 22
"""Largest Minkowski distance matrix computed in one call. ``torch.cdist`` in direct mode
allocates only its output."""

_CUSTOM_METRIC_ELEMENTS_PER_CALL = 1 << 24
"""Memory bound of one batched custom-metric call, in elements: the number of pairs times
the squared size of one sample, which covers a metric that compares every element of one
sample with every element of the other (such as :func:`hausdorff_metric`)."""


def _minkowski_distances(p: float) -> Distances:
    def distances(samples: Tensor, representatives: Tensor) -> Tensor:
        return torch.cdist(samples, representatives, p=p, compute_mode=_DIRECT_DISTANCES)

    return distances


def _custom_metric_distances(metric_fn: Callable[[Tensor, Tensor], Tensor]) -> Distances:
    """Every ``metric_fn(sample, representative)`` pair, through nested :func:`torch.vmap`."""
    over_representatives = torch.vmap(metric_fn, in_dims=(None, 0))
    return torch.vmap(over_representatives, in_dims=(0, None))


def _keep_nearest(
    nearest_distance: Tensor, nearest: Tensor, distances: Tensor, first_column: int
) -> None:
    """Fold a block of distance columns into each row's running nearest representative.

    Equivalent to ``argmin`` over all columns seen so far, column order preserved: ties
    keep the earlier column, and a ``NaN`` distance wins (``torch.argmin`` treats it as the
    minimum), so the result does not depend on how the columns were split.

    :param nearest_distance: Running minimum per row, shape ``(rows,)``; updated in place.
    :param nearest: Running argmin per row (group index), shape ``(rows,)``; updated in place.
    :param distances: New columns, shape ``(rows, columns)``.
    :param first_column: Group index of the first new column.
    """
    # argmin + gather rather than ``Tensor.min(dim=...)``: on the CPU (torch 2.13) the
    # latter enters a parallel region even for a 2 x 2 input, which took ~12 ms per call
    # with 24 threads on a fully loaded machine, against ~2 us for argmin.
    column = distances.argmin(dim=1)
    column_distance = distances.gather(1, column.unsqueeze(1)).squeeze(1)
    take_new = torch.stack((nearest_distance, column_distance), dim=1).argmin(dim=1).bool()
    nearest_distance.copy_(torch.where(take_new, column_distance, nearest_distance))
    nearest.copy_(torch.where(take_new, column + first_column, nearest))


def _leader_groups(
    X: Tensor, threshold: Tensor, distances: Distances, *, block_rows: int, column_chunk: int
) -> tuple[Tensor, list[int]]:
    """Nearest-leader grouping of the rows of ``X``, in order.

    Row ``i`` joins the nearest representative founded before it (ties: the earliest) if
    that distance is at most ``threshold`` and otherwise founds a new group. Rows are taken
    in blocks: the block's distances to the current representatives come from one batched
    call per ``column_chunk`` representatives. Every row before the block's first row whose
    nearest distance exceeds ``threshold`` is assigned at once. That row founds a group,
    only the new representative's column is computed for the rows after it, and the search
    continues from the next row. The labels are those of the row-by-row loop; the cost is
    ``O(N * K)`` distance evaluations with about ``K + N / block_rows`` host
    synchronizations.

    :param X: Rows to group, shape ``(N, *feature_shape)``, ``N >= 1``.
    :param threshold: 0-dimensional tensor in ``X``'s dtype and device.
    :param distances: Batched metric, see :data:`Distances`.
    :param block_rows: Rows per block.
    :param column_chunk: Representatives per batched distance call.
    :return: ``(labels, representative_rows)``: ``int64`` labels of shape ``(N,)`` on
        ``X``'s device, and the row that founded each group, in group order.
    """
    n = X.shape[0]
    labels = torch.zeros(n, dtype=torch.int64, device=X.device)
    representative_rows = [0]
    exceeds = torch.empty(block_rows + 1, dtype=torch.bool, device=X.device)

    for start in range(1, n, block_rows):
        block = X[start : start + block_rows]
        rows = block.shape[0]
        representatives = X[torch.as_tensor(representative_rows, device=X.device)]
        nearest_distance = torch.full((rows,), float("inf"), dtype=X.dtype, device=X.device)
        nearest = torch.zeros(rows, dtype=torch.int64, device=X.device)
        for first in range(0, len(representative_rows), column_chunk):
            chunk = representatives[first : first + column_chunk]
            _keep_nearest(nearest_distance, nearest, distances(block, chunk), first)

        # The sentinel at index ``rows`` makes argmax return ``rows`` when no row exceeds.
        block_exceeds = exceeds[: rows + 1]
        block_exceeds[rows] = True
        position = 0
        while True:
            torch.gt(nearest_distance[position:], threshold, out=block_exceeds[position:rows])
            founder = position + int(block_exceeds[position:].view(torch.uint8).argmax())
            if founder == rows:
                break
            group = len(representative_rows)
            representative_rows.append(start + founder)
            nearest[founder] = group
            rest = founder + 1
            if rest < rows:
                new_column = distances(block[rest:], block[founder : founder + 1])
                _keep_nearest(nearest_distance[rest:], nearest[rest:], new_column, group)
            position = rest

        labels[start : start + rows] = nearest

    return labels, representative_rows


class PairwiseComparisonClusterer(DisplayNameMixin, ArrayClusterMixin, BaseEstimator):
    """Nearest-leader sequential clustering for basin stability analysis (unsupervised learning).

    Each sample, in input order, is compared against the current group representatives
    only: it joins the nearest representative if that distance is at most ``threshold``,
    and otherwise becomes a new representative itself. Representatives are fixed once
    created (no centroid update, no merging), so the partition depends on input order.

    This is a port of Attractors.jl's ``GroupViaPairwiseComparison`` (introduced in v1.12;
    the test suite compares labels with Attractors.jl v1.38.4,
    https://doi.org/10.5281/zenodo.20729175). The one intended difference is a constant
    feature column under ``rescale_features=True``: Attractors.jl divides by a zero range,
    the column becomes ``NaN``, every distance becomes ``NaN`` and every sample lands in
    group 1; here the column becomes ``0`` and the other columns still separate groups.

    The rule is the nearest-leader variant of the Leader algorithm in Hartigan (1975),
    *Clustering Algorithms*, Wiley, §3.2-3.4: Hartigan's base rule assigns a sample to the
    *first* leader within the threshold, and §3.4 proposes assigning it to the *closest*
    leader, which is the rule used here. Cost is ``O(N * K)`` metric evaluations for ``N``
    samples and ``K`` groups, compared with the ``O(N^2)`` distance matrix of density-based
    clustering.

    Runs entirely in plain ``torch`` on whatever device ``X`` is already on; there is no
    optional GPU library to resolve, unlike :class:`~pybasin.predictors.dbscan_clusterer.DBSCANClusterer`.
    Samples are processed in blocks: each block's distances to the current representatives
    are computed in batched calls, every sample before the block's next new group is
    assigned at once, and only the new representative's distances are added for the rest
    of the block. The labels are exactly those of the sample-by-sample rule above; the
    host waits on the device about once per block and once per new group.

    :ivar n_groups_: Number of groups found, ``K``.
    :ivar representative_indices_: ``numpy`` ``int64`` array of shape ``(K,)``: the row of
        ``X`` that founded each group, in group order.
    :ivar representatives_: The founding rows themselves, ``X[representative_indices_]``,
        taken from the input before any rescaling. Mirrors ``X``'s type/device.
    :ivar rescale_min_: Per-column minimum used for rescaling, shape ``(n_features,)``.
        Set only when ``rescale_features=True`` and ``X`` is non-empty. Mirrors ``X``'s
        type/device.
    :ivar rescale_range_: Per-column ``max - min`` used for rescaling, with ``1``
        substituted for constant columns, so the rescaled features are exactly
        ``(X - rescale_min_) / rescale_range_``. Set only when ``rescale_features=True`` and
        ``X`` is non-empty. Mirrors ``X``'s type/device.
    :ivar resolved_params_: The constructor parameters used by the last fit.

    Example, grouping trajectory tails (point sets) by Hausdorff distance:

    .. code-block:: python

        import torch
        from pybasin.predictors import PairwiseComparisonClusterer, hausdorff_metric

        # 100 samples, each the last 50 states of a 2D trajectory.
        tails = torch.randn(100, 50, 2, dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=0.5, metric=hausdorff_metric, rescale_features=False
        )
        labels = clusterer.fit_predict(tails)  # shape (100,), values 0 .. n_groups_ - 1
    """

    def __init__(
        self,
        threshold: float = 0.1,
        *,
        metric: Metric = "minkowski",
        p: float = 2.0,
        rescale_features: bool = True,
    ):
        """
        :param threshold: Maximum distance between a sample and a group representative for
            the sample to join that group; strictly greater than ``threshold`` starts a new
            group. Equality joins the existing group.
        :param metric: ``"minkowski"`` (default) computes
            ``(sum(|a - b|^p))^(1/p)`` from the coordinate differences, via one batched
            :func:`torch.cdist` call per block. Any other callable
            ``metric(a, b) -> Tensor`` (scalar), called as ``metric(sample, representative)``,
            is evaluated for many pairs at once through nested :func:`torch.vmap`, so it
            must work under :func:`torch.vmap`, e.g. :func:`hausdorff_metric` for
            matrix-valued (point-set) features.
        :param p: Minkowski exponent; only meaningful when ``metric="minkowski"``.
            ``p=2.0`` is Euclidean, ``p=1.0`` is Manhattan.
        :param rescale_features: If ``True`` (default), min-max rescale each feature column
            into ``[0, 1]`` over the whole batch before grouping; a constant column becomes
            ``0`` rather than dividing by zero. Must be ``False`` for matrix-valued features
            (``X.ndim == 3``) — per-column min-max has no coherent meaning on a point set.
        """
        self.threshold = threshold
        self.metric = metric
        self.p = p
        self.rescale_features = rescale_features

    def fit_predict(self, X: TArray, y: Any = None) -> TArray:
        """
        Group features via sequential leader clustering.

        :param X: Feature array of shape ``(n_samples, n_features)`` for
            ``metric="minkowski"`` or a vector-valued custom metric, or
            ``(n_samples, M, D)`` (one size-``M`` point set per sample) for a matrix-valued
            custom metric such as :func:`hausdorff_metric`.
            Floating-point ``X`` is grouped in its own dtype; integer or boolean ``X`` is
            grouped in ``float64``.
        :param y: Ignored (present for sklearn API compatibility).
        :return: Zero-based, contiguous group labels, one per sample. Never ``-1`` — every
            sample is assigned to some group. Mirrors ``X``'s type/device.
        :raises ValueError: If ``X`` isn't 2- or 3-dimensional, if ``X`` is complex, if
            ``metric="minkowski"`` or ``rescale_features=True`` with 3-dimensional
            (matrix-valued) ``X``, if ``metric`` is neither ``"minkowski"`` nor callable, or
            if ``threshold`` is NaN.
        """
        if math.isnan(self.threshold):
            raise ValueError("threshold must not be NaN")
        if self.metric != "minkowski" and not callable(self.metric):
            raise ValueError(
                f"metric must be 'minkowski' or a callable metric(a, b) -> Tensor, "
                f"got {self.metric!r}"
            )

        X_tensor = X if isinstance(X, Tensor) else torch.from_numpy(X)  # pyright: ignore[reportUnknownMemberType]
        if X_tensor.is_complex():
            raise ValueError(f"X must be real-valued, got dtype {X_tensor.dtype}")
        if X_tensor.ndim not in (2, 3):
            raise ValueError(
                "X must be 2D (n_samples, n_features) or 3D (n_samples, M, D) for "
                f"matrix-valued features, got shape {tuple(X_tensor.shape)}"
            )
        if self.metric == "minkowski" and X_tensor.ndim != 2:
            raise ValueError(
                "metric='minkowski' requires 2D vector-valued X; matrix-valued features "
                "(X.ndim == 3) need a custom metric such as hausdorff_metric."
            )
        if self.rescale_features and X_tensor.ndim != 2:
            raise ValueError(
                "rescale_features=True requires 2D vector-valued X; matrix-valued features "
                "(X.ndim == 3) have no coherent per-column min-max. Pass rescale_features=False."
            )

        self.resolved_params_ = self._canonical_parameters()
        for attribute in ("rescale_min_", "rescale_range_"):
            if hasattr(self, attribute):
                delattr(self, attribute)

        n = X_tensor.shape[0]
        if n == 0:
            self.n_groups_ = 0
            self.representative_indices_ = np.empty(0, dtype=np.int64)
            self.representatives_ = mirror_tensor(
                X_tensor.new_zeros((0, *X_tensor.shape[1:])), like=X
            )
            empty_labels = torch.empty(0, dtype=torch.int64, device=X_tensor.device)
            return mirror_tensor(empty_labels, like=X)

        working = X_tensor if X_tensor.is_floating_point() else X_tensor.to(torch.float64)
        if self.rescale_features:
            working, column_min, column_range = _rescale_columns_01(working)
            self.rescale_min_ = mirror_tensor(column_min, like=X)
            self.rescale_range_ = mirror_tensor(column_range, like=X)

        block_rows, column_chunk = self._block_shape(working)
        labels, representative_rows = _leader_groups(
            working,
            torch.as_tensor(self.threshold, dtype=working.dtype, device=working.device),
            self._distances(),
            block_rows=block_rows,
            column_chunk=column_chunk,
        )

        self.n_groups_ = len(representative_rows)
        self.representative_indices_ = np.asarray(representative_rows, dtype=np.int64)
        self.representatives_ = mirror_tensor(
            X_tensor[torch.as_tensor(representative_rows, device=X_tensor.device)], like=X
        )

        return mirror_tensor(labels, like=X)

    def _distances(self) -> Distances:
        metric = self.metric
        if isinstance(metric, str):
            return _minkowski_distances(self.p)
        return _custom_metric_distances(metric)

    def _block_shape(self, working: Tensor) -> tuple[int, int]:
        """``(block_rows, column_chunk)`` for :func:`_leader_groups` on ``working``."""
        if self.metric == "minkowski":
            pairs_per_call = _MINKOWSKI_PAIRS_PER_CALL
        else:
            sample_size = math.prod(working.shape[1:])
            pairs_per_call = max(1, _CUSTOM_METRIC_ELEMENTS_PER_CALL // sample_size**2)
        device_rows = _BLOCK_ROWS_CPU if working.device.type == "cpu" else _BLOCK_ROWS_ACCELERATOR
        block_rows = max(1, min(device_rows, working.shape[0] - 1, pairs_per_call))
        return block_rows, max(1, pairs_per_call // block_rows)

    def _canonical_parameters(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "metric": self.metric,
            "p": self.p,
            "rescale_features": self.rescale_features,
        }
