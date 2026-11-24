# pyright: reportPrivateUsage=false
"""API, kernel, and edge-case correctness tests for `PairwiseComparisonClusterer` and
`hausdorff_metric`, using hand-computed and synthetic data only.

Numerical parity against real Attractors.jl output lives in
`packages/pybasin/tests/accuracy/pairwise/test_algorithmic_cases.py`.
"""

import os
import subprocess
import sys
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
import torch
from sklearn.base import clone  # type: ignore[import-untyped]
from test_support import requires_cuda

from pybasin.predictors.pairwise_comparison_clusterer import (
    Metric,
    PairwiseComparisonClusterer,
    _rescale_columns_01,
    hausdorff_metric,
)


def _vector_norm(x: torch.Tensor, *, ord: float = 2.0, dim: int | None = None) -> torch.Tensor:
    return cast(torch.Tensor, torch.linalg.vector_norm(x, ord=ord, dim=dim))  # pyright: ignore[reportUnknownMemberType]


def _minkowski_reference(p: float) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    def distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _vector_norm(a - b, ord=p)

    return distance


def _hausdorff_reference(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = _vector_norm(a[:, None, :] - b[None, :, :], dim=-1)
    return torch.maximum(d.amin(dim=1).amax(), d.amin(dim=0).amax())


def _reference_leader_loop(
    X: torch.Tensor, threshold: float, metric: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> tuple[np.ndarray, np.ndarray]:
    """The Attractors.jl loop, one sample and one representative at a time.

    Distances come from ``metric`` on single pairs, never from ``torch.cdist``, so this
    oracle shares no distance code with the kernel under test. ``threshold`` is rounded to
    ``X``'s dtype, as the clusterer compares in that dtype.

    :return: ``(labels, representative_indices)``.
    """
    threshold = float(torch.tensor(threshold, dtype=X.dtype))
    labels = np.zeros(X.shape[0], dtype=np.int64)
    representative_indices = [0]
    for i in range(1, X.shape[0]):
        distances = [float(metric(X[i], X[r])) for r in representative_indices]
        nearest = int(np.argmin(distances))
        if distances[nearest] > threshold:
            labels[i] = len(representative_indices)
            representative_indices.append(i)
        else:
            labels[i] = nearest
    return labels, np.asarray(representative_indices, dtype=np.int64)


def _fix_block_shape(monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int] | None) -> None:
    """Fixes ``(block_rows, column_chunk)`` of every fit; ``None`` keeps the device default."""
    if shape is not None:

        def fixed_shape(
            _self: PairwiseComparisonClusterer, _working: torch.Tensor
        ) -> tuple[int, int]:
            return shape

        monkeypatch.setattr(PairwiseComparisonClusterer, "_block_shape", fixed_shape)


BLOCK_SHAPES = [
    pytest.param(None, id="default-blocks"),
    pytest.param((1, 1), id="1-row-1-column"),
    pytest.param((2, 1), id="2-rows-1-column"),
    pytest.param((5, 3), id="5-rows-3-columns"),
    pytest.param((16, 1 << 20), id="16-rows-all-columns"),
]


def _grid_batch(
    dtype: torch.dtype, *, n: int = 300, seed: int = 0, founders_at: tuple[int, ...] = ()
) -> torch.Tensor:
    """Integer points in ``[0, 8]^2`` (rows 0 and 1 are the corners), so every distance is
    exact and equal distances (ties, samples exactly at an integer threshold) are common.

    Each row in ``founders_at`` moves far from all other rows, so it founds a group at
    ``threshold=1``; the row two after it moves to distance exactly 1 from it and joins.
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 9, size=(n, 2)).astype(np.float64)
    X[0], X[1] = [0.0, 0.0], [8.0, 8.0]
    for k, row in enumerate(founders_at):
        X[row] = [64.0 * (k + 1), 0.0]
    for row in founders_at:
        if row + 2 < n and row + 2 not in founders_at:
            X[row + 2] = X[row] + [0.0, 1.0]
    return torch.tensor(X, dtype=dtype)


def _point_set_batch(dtype: torch.dtype) -> torch.Tensor:
    """120 sets of 30 points around 40 centres, grouped into more than 25 groups at 0.3."""
    rng = np.random.default_rng(4)
    centres = rng.uniform(0, 20, size=(40, 2))
    return torch.tensor(
        np.stack([centres[i % 40] + rng.normal(scale=0.05, size=(30, 2)) for i in range(120)]),
        dtype=dtype,
    )


def _continuous_batch(dtype: torch.dtype, n: int = 400, seed: int = 3) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return torch.tensor(rng.uniform(size=(n, 3)) * [1.0, 10.0, 0.1], dtype=dtype)


def _assert_matches_reference(
    X: torch.Tensor,
    threshold: float,
    *,
    rescale_features: bool,
    metric: Metric = "minkowski",
    device: str = "cpu",
) -> np.ndarray:
    """``fit_predict`` on ``X`` (moved to ``device``) equals `_reference_leader_loop` on the
    CPU: labels, group count and representative rows.

    :return: The reference representative rows.
    """
    working = X
    if rescale_features:
        column_min = X.amin(dim=0)
        column_range = X.amax(dim=0) - column_min
        working = (X - column_min) / torch.where(column_range == 0, 1.0, column_range)
    reference = _minkowski_reference(2.0) if metric == "minkowski" else _hausdorff_reference
    expected_labels, expected_rows = _reference_leader_loop(working, threshold, reference)

    clusterer = PairwiseComparisonClusterer(
        threshold, metric=metric, rescale_features=rescale_features
    )
    labels = clusterer.fit_predict(X.to(device))

    assert isinstance(labels, torch.Tensor)
    assert labels.device.type == device
    np.testing.assert_array_equal(labels.cpu().numpy(), expected_labels)
    assert clusterer.n_groups_ == len(expected_rows)
    np.testing.assert_array_equal(clusterer.representative_indices_, expected_rows)
    assert isinstance(clusterer.representatives_, torch.Tensor)
    assert clusterer.representatives_.device.type == device
    return expected_rows


class TestInitIsAssignmentOnly:
    def test_defaults(self):
        c = PairwiseComparisonClusterer()
        assert c.threshold == 0.1
        assert c.metric == "minkowski"
        assert c.p == 2.0
        assert c.rescale_features is True
        assert not hasattr(c, "resolved_params_")

    def test_clone_roundtrip(self):
        c = PairwiseComparisonClusterer(
            0.5,
            metric=hausdorff_metric,
            p=1.0,
            rescale_features=False,
        )
        cloned = clone(c)
        assert cloned.threshold == 0.5
        assert cloned.metric is hausdorff_metric
        assert cloned.p == 1.0
        assert cloned.rescale_features is False


class TestValidation:
    def test_rejects_unknown_string_metric(self):
        with pytest.raises(ValueError, match="metric"):
            PairwiseComparisonClusterer(metric="euclidean").fit_predict(  # type: ignore[arg-type]
                np.zeros((3, 2))
            )

    def test_rejects_wrong_ndim(self):
        with pytest.raises(ValueError, match="2D"):
            PairwiseComparisonClusterer().fit_predict(np.zeros((3, 2, 2, 2)))

    def test_rejects_minkowski_with_matrix_features(self):
        with pytest.raises(ValueError, match="minkowski"):
            PairwiseComparisonClusterer(rescale_features=False).fit_predict(np.zeros((3, 4, 2)))

    def test_rejects_rescale_with_matrix_features(self):
        X = np.zeros((3, 4, 2))
        with pytest.raises(ValueError, match="rescale_features"):
            PairwiseComparisonClusterer(metric=hausdorff_metric, rescale_features=True).fit_predict(
                X
            )


class TestEmptyAndSingletonBatches:
    def test_empty_batch_returns_empty_labels(self):
        c = PairwiseComparisonClusterer()
        labels = c.fit_predict(np.zeros((0, 3)))
        assert labels.shape == (0,)
        assert labels.dtype == np.int64
        assert c.n_groups_ == 0
        assert c.representative_indices_.shape == (0,)

    def test_singleton_batch_is_its_own_group(self):
        c = PairwiseComparisonClusterer()
        labels = c.fit_predict(np.array([[1.0, 2.0]]))
        np.testing.assert_array_equal(labels, [0])
        assert c.n_groups_ == 1


class TestExactThresholdInclusion:
    def test_equal_to_threshold_joins_existing_group(self):
        X = np.array([[0.0], [1.0]])
        c = PairwiseComparisonClusterer(threshold=1.0, rescale_features=False)
        labels = c.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 0])
        assert c.n_groups_ == 1

    def test_just_above_threshold_creates_new_group(self):
        X = np.array([[0.0], [1.0 + 1e-6]])
        c = PairwiseComparisonClusterer(threshold=1.0, rescale_features=False)
        labels = c.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1])
        assert c.n_groups_ == 2


class TestFirstRepresentativeTieBreak:
    def test_ties_pick_first_representative(self):
        # point0=-1 -> group0 (rep=-1). point1=1: dist to rep0 = 2 > 1.5 -> group1 (rep=1).
        # point2=0: equidistant (1.0) from both reps -> ties join the FIRST (group0).
        X = np.array([[-1.0], [1.0], [0.0]])
        c = PairwiseComparisonClusterer(threshold=1.5, rescale_features=False)
        labels = c.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 0])


class TestNearestNotFirstLeader:
    def test_joins_nearest_representative_even_when_first_is_within_threshold(self):
        # reps: 0.0 (group0) and 1.5 (group1, 1.5 > threshold from 0.0).
        # point 0.9 is within threshold of BOTH (0.9 and 0.6): it joins the nearest
        # (group1), where a first-within-threshold leader rule would pick group0.
        X = np.array([[0.0], [1.5], [0.9]])
        c = PairwiseComparisonClusterer(threshold=1.0, rescale_features=False)
        labels = c.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 1])


class TestNoTransitiveClosure:
    def test_no_chaining_through_intermediate_points(self):
        # B joins A's group (dist 0.9 <= 1.0). C is far from A (dist 1.8 > 1.0) and
        # becomes a new group, even though dist(B, C) = 0.9 <= 1.0 -- C only ever compares
        # against representatives, and B never became one.
        X = np.array([[0.0], [0.9], [1.8]])
        c = PairwiseComparisonClusterer(threshold=1.0, rescale_features=False)
        labels = c.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 0, 1])


class TestOrderDependence:
    def test_permuted_order_changes_the_partition(self):
        original = np.array([[0.0], [0.9], [1.8]])
        permuted = original[[2, 1, 0]]

        labels_original = PairwiseComparisonClusterer(
            threshold=1.0, rescale_features=False
        ).fit_predict(original)
        labels_permuted = PairwiseComparisonClusterer(
            threshold=1.0, rescale_features=False
        ).fit_predict(permuted)

        # original: 0.0 and 0.9 share a group, 1.8 is alone.
        assert labels_original[0] == labels_original[1] != labels_original[2]
        # permuted (mapped back to original indices [2, 1, 0]): 0.9 and 1.8 share a
        # group instead, 0.0 is alone -- a different partition, not just different labels.
        remapped = np.empty(3, dtype=labels_permuted.dtype)
        remapped[[2, 1, 0]] = labels_permuted
        assert remapped[1] == remapped[2] != remapped[0]


class TestRescaling:
    def test_rescale_maps_columns_to_01(self):
        X = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
        c = PairwiseComparisonClusterer(rescale_features=True)
        c.fit_predict(X)
        np.testing.assert_allclose(c.rescale_min_, [0.0, 10.0])
        np.testing.assert_allclose(c.rescale_range_, [10.0, 20.0])

    def test_constant_column_becomes_zero_not_nan(self):
        X = torch.tensor([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
        scaled, _column_min, column_range = _rescale_columns_01(X)
        assert torch.equal(scaled[:, 0], torch.zeros(3, dtype=scaled.dtype))
        assert not torch.isnan(scaled).any()
        assert column_range[0] == 1.0

    def test_constant_column_does_not_collapse_groups(self):
        # Column 0 is constant; column 1 separates two clouds after rescaling to [0, 1].
        X = np.array([[5.0, 0.0], [5.0, 0.01], [5.0, 10.0], [5.0, 10.01]])
        c = PairwiseComparisonClusterer(threshold=0.1, rescale_features=True)
        labels = c.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])

    def test_rescale_false_does_not_set_rescale_attrs(self):
        c = PairwiseComparisonClusterer(rescale_features=False)
        c.fit_predict(np.array([[0.0], [1.0]]))
        assert not hasattr(c, "rescale_min_")
        assert not hasattr(c, "rescale_range_")

    @pytest.mark.parametrize(
        ("second_rescale", "second_n"),
        [pytest.param(False, 2, id="rescale-off"), pytest.param(True, 0, id="empty")],
    )
    def test_refit_clears_rescale_attrs(self, second_rescale: bool, second_n: int):
        c = PairwiseComparisonClusterer(rescale_features=True)
        c.fit_predict(np.array([[0.0], [1.0]]))
        assert hasattr(c, "rescale_min_")

        c.rescale_features = second_rescale
        c.fit_predict(np.zeros((second_n, 1)))
        assert not hasattr(c, "rescale_min_")
        assert not hasattr(c, "rescale_range_")


class TestInputDtypes:
    @pytest.mark.parametrize("rescale_features", [False, True])
    def test_integer_features_group_like_float64(self, rescale_features: bool):
        X_int = np.array([[0, 0], [1, 1], [3, 0], [3, 1]], dtype=np.int64)
        c_int = PairwiseComparisonClusterer(threshold=1.5, rescale_features=rescale_features)
        c_float = PairwiseComparisonClusterer(threshold=1.5, rescale_features=rescale_features)

        labels_int = c_int.fit_predict(X_int)
        labels_float = c_float.fit_predict(X_int.astype(np.float64))

        np.testing.assert_array_equal(labels_int, labels_float)
        np.testing.assert_array_equal(c_int.representatives_, X_int[c_int.representative_indices_])
        assert c_int.representatives_.dtype == np.int64

    def test_integer_features_keep_a_fractional_threshold(self):
        # dist((0, 0), (1, 1)) = sqrt(2) ~ 1.414 <= 1.5 joins; a threshold truncated to the
        # integer 1 would split the two samples.
        X = np.array([[0, 0], [1, 1]], dtype=np.int64)
        labels = PairwiseComparisonClusterer(threshold=1.5, rescale_features=False).fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 0])

    def test_integer_point_sets_with_custom_metric(self):
        X = np.array([[[0, 0], [1, 0]], [[0, 0], [1, 0]], [[5, 5], [6, 5]]], dtype=np.int32)
        labels = PairwiseComparisonClusterer(
            threshold=0.5, metric=hausdorff_metric, rescale_features=False
        ).fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 0, 1])

    def test_rejects_complex_features(self):
        with pytest.raises(ValueError, match="real-valued"):
            PairwiseComparisonClusterer().fit_predict(np.zeros((3, 2), dtype=np.complex128))


class TestDistancePrecision:
    """Distances come from coordinate differences, so they don't depend on how many rows
    and representatives one batched call covers, and nearby float32 points stay apart."""

    @pytest.mark.parametrize("j", range(1, 40, 3))
    def test_sample_exactly_at_threshold_joins_at_every_block_shape(
        self, j: int, monkeypatch: pytest.MonkeyPatch
    ):
        rng = np.random.default_rng(j)
        X = torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float64)
        threshold = float(_vector_norm(X[0] - X[j]))
        assert float(torch.cdist(X[:1], X[j : j + 1])) == threshold

        labels_by_shape: list[torch.Tensor] = []
        for shape in ((1, 1), (64, 64)):
            _fix_block_shape(monkeypatch, shape)
            clusterer = PairwiseComparisonClusterer(threshold, rescale_features=False)
            labels_by_shape.append(clusterer.fit_predict(X))
        torch.testing.assert_close(labels_by_shape[0], labels_by_shape[1])
        expected, _ = _reference_leader_loop(X, threshold, _minkowski_reference(2.0))
        np.testing.assert_array_equal(labels_by_shape[0].numpy(), expected)

    @pytest.mark.parametrize("shape", [(1, 1), (64, 64)])
    @pytest.mark.parametrize(
        ("threshold", "joins_first_group"),
        [pytest.param(1e-4, False, id="below-distance"), pytest.param(3e-4, True, id="above")],
    )
    def test_float32_distance_of_1e_4_with_many_representatives(
        self,
        shape: tuple[int, int],
        threshold: float,
        joins_first_group: bool,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # 39 scattered points, then a 40th point 1.73e-4 from the first. With 39
        # representatives the row count is past torch.cdist's 25-row switch to its
        # matrix-multiply form, whose float32 result for this pair is off by more than the
        # distance itself.
        rng = np.random.default_rng(0)
        scattered = torch.tensor(rng.uniform(0, 10, size=(39, 3)), dtype=torch.float32)
        near = scattered[0] + 1e-4
        X = torch.cat([scattered, near[None, :]])

        _fix_block_shape(monkeypatch, shape)
        c = PairwiseComparisonClusterer(threshold=threshold, rescale_features=False)
        labels = c.fit_predict(X)

        assert int(labels[-1]) == (0 if joins_first_group else 39)
        assert c.n_groups_ == (39 if joins_first_group else 40)

    def test_hausdorff_of_float32_sets_offset_by_1e_4(self):
        rng = np.random.default_rng(0)
        a = torch.tensor(rng.uniform(0, 10, size=(30, 2)), dtype=torch.float32)
        b = a + 1e-4
        expected = float(_hausdorff_reference(a.double(), b.double()))
        assert float(hausdorff_metric(a, b)) == pytest.approx(expected, rel=1e-2)

    def test_hausdorff_of_identical_30_point_sets_is_zero(self):
        rng = np.random.default_rng(1)
        a = torch.tensor(rng.uniform(0, 10, size=(30, 3)), dtype=torch.float64)
        assert float(hausdorff_metric(a, a)) == 0.0


class TestRepeatedCallStateReplacement:
    def test_second_call_replaces_first_call_state(self):
        c = PairwiseComparisonClusterer(threshold=1.0, rescale_features=False)
        c.fit_predict(np.array([[0.0], [0.0], [0.0]]))
        assert c.n_groups_ == 1

        c.fit_predict(np.array([[0.0], [5.0], [10.0]]))
        assert c.n_groups_ == 3
        assert c.representative_indices_.shape == (3,)


class TestHausdorffMetric:
    def test_matches_hand_computed_example(self):
        a = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
        b = torch.tensor([[0.0, 0.0]])
        # Every point in a is within {0, 1} of b's single point (max=1); b's point is
        # within {0} of its nearest point in a (max=0). Hausdorff = max(1, 0) = 1.
        assert float(hausdorff_metric(a, b)) == pytest.approx(1.0)

    def test_zero_for_identical_sets(self):
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert float(hausdorff_metric(a, a)) == pytest.approx(0.0)

    def test_symmetric(self):
        a = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
        b = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        assert float(hausdorff_metric(a, b)) == pytest.approx(float(hausdorff_metric(b, a)))


class TestBlockedMatchesReferenceLoop:
    """``fit_predict`` against the one-sample-at-a-time reference loop, label for label, for
    block shapes from one row and one representative per distance call up to the device
    default."""

    @pytest.mark.parametrize("shape", BLOCK_SHAPES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("rescale_features", [False, True])
    def test_integer_grid_with_ties_and_samples_at_threshold(
        self,
        shape: tuple[int, int] | None,
        dtype: torch.dtype,
        rescale_features: bool,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Rescaling divides by the range 8, so the rescaled grid stays exact at 1/8.
        _fix_block_shape(monkeypatch, shape)
        threshold = 0.125 if rescale_features else 1.0
        rows = _assert_matches_reference(
            _grid_batch(dtype), threshold, rescale_features=rescale_features
        )
        assert len(rows) > 10

    @pytest.mark.parametrize("shape", BLOCK_SHAPES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(("rescale_features", "threshold"), [(False, 0.2), (True, 0.12)])
    def test_continuous_points_with_many_groups(
        self,
        shape: tuple[int, int] | None,
        dtype: torch.dtype,
        rescale_features: bool,
        threshold: float,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _fix_block_shape(monkeypatch, shape)
        rows = _assert_matches_reference(
            _continuous_batch(dtype, n=300), threshold, rescale_features=rescale_features
        )
        assert len(rows) > 100

    @pytest.mark.parametrize("block_rows", [4, 7])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_new_groups_at_the_first_and_last_row_of_a_block(
        self, block_rows: int, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
    ):
        # Row 0 founds group 0; rows 1, 2, ... are taken in blocks
        # [1, 1 + b), [1 + b, 1 + 2b), ..., whose first rows are 1 + k * b and whose last
        # rows are (k + 1) * b.
        firsts = tuple(1 + k * block_rows for k in (0, 2, 5))
        lasts = tuple((k + 1) * block_rows for k in (1, 3, 5))
        X = _grid_batch(dtype, n=1 + 8 * block_rows, founders_at=firsts + lasts)

        _fix_block_shape(monkeypatch, (block_rows, 2))
        rows = _assert_matches_reference(X, 1.0, rescale_features=False)

        assert set(firsts + lasts) <= set(rows.tolist())

    def test_nan_sample_joins_the_first_group(self, monkeypatch: pytest.MonkeyPatch):
        # Every distance from a NaN sample is NaN; NaN is the minimum (torch and Julia's
        # findmin both return the first NaN) and is not above the threshold.
        X = _grid_batch(torch.float64, n=40)
        X[5, 0] = float("nan")
        X[9] = float("nan")

        _fix_block_shape(monkeypatch, (4, 2))
        rows = _assert_matches_reference(X, 1.0, rescale_features=False)

        assert 5 not in rows and 9 not in rows

    @pytest.mark.parametrize("shape", [s for s in BLOCK_SHAPES if s.id != "2-rows-1-column"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_hausdorff_point_sets(
        self, shape: tuple[int, int] | None, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
    ):
        _fix_block_shape(monkeypatch, shape)
        rows = _assert_matches_reference(
            _point_set_batch(dtype), 0.3, rescale_features=False, metric=hausdorff_metric
        )
        assert len(rows) > 25


@pytest.mark.parametrize("threshold", [float("inf"), 1e100])
@pytest.mark.parametrize("as_numpy", [False, True])
def test_large_threshold_seeds_one_representative(threshold: float, as_numpy: bool) -> None:
    values = np.array([[0.0], [1.0]], dtype=np.float32)
    inputs = values if as_numpy else torch.tensor(values)
    clusterer = PairwiseComparisonClusterer(threshold=threshold)
    labels = clusterer.fit_predict(inputs)

    np.testing.assert_array_equal(np.asarray(labels), [0, 0])
    assert clusterer.n_groups_ == 1
    np.testing.assert_array_equal(clusterer.representative_indices_, [0])
    np.testing.assert_array_equal(np.asarray(clusterer.representatives_), values[:1])


def test_nan_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="threshold must not be NaN"):
        PairwiseComparisonClusterer(threshold=float("nan")).fit_predict(np.array([[0.0]]))


def test_predictor_import_preserves_caller_compiler_policy() -> None:
    script = """
import torch
torch._dynamo.config.recompile_limit = 128
from pybasin.predictors import HistogramClusterer, PairwiseComparisonClusterer
assert torch._dynamo.config.recompile_limit == 128
PairwiseComparisonClusterer().fit_predict(torch.tensor([[0.0], [1.0]]))
assert torch._dynamo.config.recompile_limit == 128
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"},
    )


@pytest.mark.gpu
@requires_cuda
class TestCudaMatchesCpuReference:
    """CUDA ``fit_predict`` against the CPU reference loop, at the default CUDA block shape
    and at small blocks."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("rescale_features", [True, False])
    def test_minkowski(self, dtype: torch.dtype, rescale_features: bool):
        threshold = 0.3 if rescale_features else 0.4
        rows = _assert_matches_reference(
            _continuous_batch(dtype), threshold, rescale_features=rescale_features, device="cuda"
        )
        assert len(rows) > 25

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_hausdorff(self, dtype: torch.dtype):
        rows = _assert_matches_reference(
            _point_set_batch(dtype),
            0.3,
            rescale_features=False,
            metric=hausdorff_metric,
            device="cuda",
        )
        assert len(rows) > 25

    @pytest.mark.parametrize("shape", BLOCK_SHAPES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("rescale_features", [False, True])
    def test_integer_grid_with_ties_and_samples_at_threshold(
        self,
        shape: tuple[int, int] | None,
        dtype: torch.dtype,
        rescale_features: bool,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _fix_block_shape(monkeypatch, shape)
        threshold = 0.125 if rescale_features else 1.0
        _assert_matches_reference(
            _grid_batch(dtype), threshold, rescale_features=rescale_features, device="cuda"
        )

    @pytest.mark.parametrize("block_rows", [4, 7])
    def test_new_groups_at_the_first_and_last_row_of_a_block(
        self, block_rows: int, monkeypatch: pytest.MonkeyPatch
    ):
        firsts = tuple(1 + k * block_rows for k in (0, 2, 5))
        lasts = tuple((k + 1) * block_rows for k in (1, 3, 5))
        X = _grid_batch(torch.float32, n=1 + 8 * block_rows, founders_at=firsts + lasts)

        _fix_block_shape(monkeypatch, (block_rows, 2))
        rows = _assert_matches_reference(X, 1.0, rescale_features=False, device="cuda")

        assert set(firsts + lasts) <= set(rows.tolist())
