"""API, kernel, and edge-case correctness tests for `HistogramClusterer`.

`TestComplexityMeasuresParity` compares labels exactly against
`fixtures/encode_fixture.json`, which `fixtures/generate_encode_fixture.jl` writes from
Attractors.jl `GroupViaHistogram` (ComplexityMeasures.jl `encode`) in the shared Julia
project `packages/pybasin/tests/accuracy/_julia_project`. The fixture records the package
versions it was generated with.
"""

import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
import torch
from sklearn.base import clone  # type: ignore[import-untyped]

from pybasin.predictors.histogram_clusterer import (
    HistogramClusterer,
    _strides_from_n_bins,  # pyright: ignore[reportPrivateUsage]
    _validate_label_capacity,  # pyright: ignore[reportPrivateUsage]
)

ENCODE_FIXTURE = Path(__file__).parent / "fixtures" / "encode_fixture.json"

BoundaryMode = Literal["searchsorted", "arithmetic"]
BOUNDARY_MODES: tuple[BoundaryMode, ...] = ("searchsorted", "arithmetic")


def _load_encode_cases() -> list[dict[str, Any]]:
    with ENCODE_FIXTURE.open() as f:
        return json.load(f)["cases"]


def _uniform_encode_case() -> dict[str, Any]:
    (case,) = [c for c in _load_encode_cases() if c["labels_precise_false"] is not None]
    return case


def _zero_based(julia_labels: list[int]) -> np.ndarray:
    """Julia's 1-based linear indices minus one; the out-of-grid label -1 is shared."""
    labels = np.asarray(julia_labels, dtype=np.int64)
    return np.where(labels == -1, -1, labels - 1)


class TestInitIsAssignmentOnly:
    def test_constructor_only_stores_parameters(self):
        grouper = HistogramClusterer(bin_edges=[[0, 1, 2]])
        assert grouper.bin_edges == [[0, 1, 2]]
        assert grouper.feature_names is None
        assert grouper.boundary_mode == "searchsorted"
        assert not hasattr(grouper, "resolved_params_")

    def test_clone_preserves_parameters(self):
        grouper = HistogramClusterer(
            bin_edges=[[0, 1, 2], [-1, 0, 1]],
            feature_names=["a", "b"],
            boundary_mode="arithmetic",
        )
        cloned = clone(grouper)
        assert cloned.bin_edges == [[0, 1, 2], [-1, 0, 1]]
        assert cloned.feature_names == ["a", "b"]
        assert cloned.boundary_mode == "arithmetic"
        assert cloned is not grouper


class TestKernelBasics:
    """1D/2D grids with exact, hand-worked expected bin indices."""

    def test_1d_interior_points_get_their_bin_index(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0, 3.0]])
        X = np.array([[0.5], [1.5], [2.5]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_1d_internal_edge_belongs_to_right_bin(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0, 3.0]])
        X = np.array([[0.0], [1.0], [2.0]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_1d_final_edge_is_out_of_range(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0, 3.0]])
        X = np.array([[3.0]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [-1])

    def test_1d_below_and_above_range(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0, 3.0]])
        X = np.array([[-0.5], [3.5]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [-1, -1])

    def test_2d_first_axis_fastest_strides(self):
        # 2 bins on axis 0, 3 bins on axis 1 -> strides = [1, 2]
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0, 3.0]])
        # cartesian (row, col) 0-based -> linear = row + col * 2
        X = np.array([
            [0.5, 0.5],  # (0, 0) -> 0
            [1.5, 0.5],  # (1, 0) -> 1
            [0.5, 1.5],  # (0, 1) -> 2
            [1.5, 1.5],  # (1, 1) -> 3
            [0.5, 2.5],  # (0, 2) -> 4
            [1.5, 2.5],  # (1, 2) -> 5
        ])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 2, 3, 4, 5])
        assert grouper.n_bins_ == (2, 3)
        assert grouper.strides_ == (1, 2)

    def test_3d_labels_use_first_axis_fastest_strides(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
        # strides = [1, 2, 4]
        X = np.array([
            [0.5, 0.5, 0.5],  # (0,0,0) -> 0
            [1.5, 0.5, 0.5],  # (1,0,0) -> 1
            [0.5, 1.5, 0.5],  # (0,1,0) -> 2
            [0.5, 0.5, 1.5],  # (0,0,1) -> 4
            [1.5, 1.5, 1.5],  # (1,1,1) -> 7
        ])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 2, 4, 7])
        assert grouper.n_bins_ == (2, 2, 2)
        assert grouper.strides_ == (1, 2, 4)

    def test_sparse_occupied_bins_keep_original_linear_ids(self):
        # A grid with 10 bins per axis but only two occupied, far apart -- labels
        # must be the true linear ids, not a 0..k-1 relabeling of occupied bins.
        edges = list(range(11))  # 10 bins, edges 0..10
        grouper = HistogramClusterer(bin_edges=[edges, edges])
        X = np.array([[0.5, 0.5], [9.5, 9.5]])
        labels = grouper.fit_predict(X)
        # (0,0) -> 0 ; (9,9) -> 9 + 9*10 = 99
        np.testing.assert_array_equal(labels, [0, 99])


class TestBoundaryModes:
    @pytest.mark.parametrize("boundary_mode", BOUNDARY_MODES)
    def test_uniform_edges_agree_on_interior_and_edge_points(self, boundary_mode: BoundaryMode):
        grouper = HistogramClusterer(
            bin_edges=[[0.0, 1.0, 2.0, 3.0, 4.0]], boundary_mode=boundary_mode
        )
        X = np.array([[0.0], [0.5], [1.0], [2.999], [4.0], [-1.0], [5.0]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 0, 1, 2, -1, -1, -1])

    @pytest.mark.parametrize(
        ("boundary_mode", "expect_last_bin"), [("searchsorted", True), ("arithmetic", False)]
    )
    @pytest.mark.parametrize(("lower", "upper", "n_bins"), [(-2.0, 2.0, 7), (-3.3, 9.1, 13)])
    def test_value_just_below_upper_edge_gets_a_deterministic_label(
        self,
        boundary_mode: BoundaryMode,
        expect_last_bin: bool,
        lower: float,
        upper: float,
        n_bins: int,
    ):
        # For these edges, floor((x - lower) / width) rounds to n_bins at
        # x = nextafter(upper, -inf): arithmetic mode puts the row out of range (as
        # ComplexityMeasures' precise=false does) instead of letting the index spill
        # into the second axis's stride. searchsorted mode finds the last bin.
        edges = np.linspace(lower, upper, n_bins + 1)
        x = np.nextafter(upper, -np.inf)
        grouper = HistogramClusterer(bin_edges=[edges, edges], boundary_mode=boundary_mode)
        labels = grouper.fit_predict(np.array([[x, lower]]))
        np.testing.assert_array_equal(labels, [n_bins - 1 if expect_last_bin else -1])

    def test_arithmetic_rejects_non_uniform_edges(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 3.0, 4.0]], boundary_mode="arithmetic")
        with pytest.raises(ValueError, match="equally spaced"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_arithmetic_rejects_non_uniform_tiny_edges(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1e-9, 3e-9]], boundary_mode="arithmetic")
        with pytest.raises(ValueError, match="equally spaced"):
            grouper.fit_predict(np.array([[0.5e-9]]))

    def test_arithmetic_rejects_edges_that_drift_by_a_fraction_of_a_bin(self):
        # Each adjacent difference is within 1e-5 of the mean width, but the middle
        # edge sits 0.045 bin widths from its uniform position.
        n_bins = 10_000
        diffs = np.ones(n_bins)
        diffs[: n_bins // 2] *= 1 + 9e-6
        diffs[n_bins // 2 :] *= 1 - 9e-6
        edges = np.concatenate([[0.0], np.cumsum(diffs)])
        grouper = HistogramClusterer(bin_edges=[edges], boundary_mode="arithmetic")
        with pytest.raises(ValueError, match="equally spaced"):
            grouper.fit_predict(np.array([[0.5]]))

    @pytest.mark.parametrize(
        "edges",
        [
            np.linspace(-1e3, 1e3, 100_001),
            np.linspace(5.35, 7.32, 15),
            -3.0 + np.arange(1001) * 0.003,
            torch.linspace(-2.0, 7.0, 513, dtype=torch.float32).numpy(),
        ],
        ids=["linspace_100k_bins", "linspace_decimal", "lower_plus_k_step", "float32_linspace"],
    )
    def test_arithmetic_accepts_rounded_uniform_edges(self, edges: np.ndarray):
        grouper = HistogramClusterer(bin_edges=[edges], boundary_mode="arithmetic")
        midpoint = (float(edges[1]) + float(edges[2])) / 2
        np.testing.assert_array_equal(grouper.fit_predict(np.array([[midpoint]])), [1])

    def test_uniform_tiny_edges_agree_between_modes(self):
        edges = [[0.0, 1e-9, 2e-9]]
        X = np.array([[0.5e-9], [1.5e-9], [2.5e-9]])
        search = HistogramClusterer(bin_edges=edges).fit_predict(X)
        arithmetic = HistogramClusterer(bin_edges=edges, boundary_mode="arithmetic").fit_predict(X)
        np.testing.assert_array_equal(arithmetic, search)
        np.testing.assert_array_equal(arithmetic, [0, 1, -1])

    @pytest.mark.parametrize("base", [2**24, 2**53])
    def test_searchsorted_preserves_large_integer_edges(self, base: int):
        edges = [base, base + 4, base + 8] if base == 2**24 else [base, base + 1, base + 2]
        X = np.array([[base + 3]] if base == 2**24 else [[base], [base + 1]], dtype=np.int64)
        labels = HistogramClusterer(bin_edges=[edges]).fit_predict(X)
        np.testing.assert_array_equal(labels, [0] if base == 2**24 else [0, 1])

    def test_searchsorted_allows_non_uniform_edges(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 3.0, 4.0]], boundary_mode="searchsorted")
        X = np.array([[0.5], [2.0], [3.5]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [0, 1, 2])


class TestEdgeCases:
    def test_nan_gives_minus_one_for_whole_row(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
        X = np.array([[float("nan"), 0.5, 0.5]])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [-1])

    def test_inf_gives_minus_one_for_whole_row(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
        X = np.array([
            [float("inf"), 0.5, 0.5],
            [0.5, float("-inf"), 0.5],
        ])
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [-1, -1])

    def test_empty_input_returns_empty_int64_labels(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0]])
        X = np.empty((0, 1))
        labels = grouper.fit_predict(X)
        assert labels.shape == (0,)
        assert labels.dtype == np.int64

    def test_wrong_feature_count_raises(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0], [0.0, 1.0]])
        with pytest.raises(ValueError, match="feature columns"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_duplicate_edges_raise(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 1.0, 2.0]])
        with pytest.raises(ValueError, match="strictly ascending"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_descending_edges_raise(self):
        grouper = HistogramClusterer(bin_edges=[[2.0, 1.0, 0.0]])
        with pytest.raises(ValueError, match="strictly ascending"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_non_finite_edges_raise(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, float("inf")]])
        with pytest.raises(ValueError, match="finite"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_too_few_edges_raise(self):
        grouper = HistogramClusterer(bin_edges=[[0.0]])
        with pytest.raises(ValueError, match="at least 2 entries"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_integer_edges_compare_float_features_without_truncation(self):
        # Truncating -0.5 to an integer would put it in bin 0 on axis 0; compared in
        # floating point it is below the grid.
        grouper = HistogramClusterer(bin_edges=[[0, 1, 2], [0.0, 1.0, 2.0]])
        X = np.array([[-0.5, 0.5], [0.5, 0.5], [1.5, 1.5]], dtype=np.float32)
        labels = grouper.fit_predict(X)
        np.testing.assert_array_equal(labels, [-1, 0, 3])
        assert labels.dtype == np.int64

    def test_float32_features_are_compared_against_float64_edges_in_float64(self):
        # float32(0.7) < 0.7 in float64, but casting the 0.7 edge to float32 would
        # make the two equal and move the point into the upper bin.
        x = np.float32(0.7)
        assert float(x) < 0.7
        grouper = HistogramClusterer(bin_edges=[[0.0, 0.7, 1.4]])
        labels = grouper.fit_predict(np.array([[x]], dtype=np.float32))
        np.testing.assert_array_equal(labels, [0])

    @pytest.mark.parametrize("shape", [(3,), (2, 1, 1)])
    def test_non_2d_input_raises(self, shape: tuple[int, ...]):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0]])
        with pytest.raises(ValueError, match="expects a 2D"):
            grouper.fit_predict(np.zeros(shape))

    @pytest.mark.parametrize(
        "bad_axis", [[[0.0, 1.0], [1.0, 2.0]], 1.0], ids=["2d_edges", "scalar_edge"]
    )
    def test_non_1d_edges_raise(self, bad_axis: Any):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0], bad_axis])
        with pytest.raises(ValueError, match=r"bin_edges\[1\] must be 1D"):
            grouper.fit_predict(np.array([[0.5, 0.5]]))

    def test_empty_bin_edges_raise(self):
        grouper = HistogramClusterer(bin_edges=[])
        with pytest.raises(ValueError, match="at least one bin_edges axis"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_empty_axis_raises(self):
        grouper = HistogramClusterer(bin_edges=[[]])
        with pytest.raises(ValueError, match="at least 2 entries"):
            grouper.fit_predict(np.array([[0.5]]))

    def test_label_capacity_validation_rejects_overflow(self):
        with pytest.raises(ValueError, match="does not fit a signed 64-bit label"):
            _validate_label_capacity([2**32, 2**32, 4])

    def test_label_capacity_validation_accepts_normal_sizes(self):
        _validate_label_capacity([100, 100, 100])  # should not raise

    def test_strides_first_axis_fastest(self):
        assert _strides_from_n_bins([3]) == [1]
        assert _strides_from_n_bins([3, 4]) == [1, 3]
        assert _strides_from_n_bins([3, 4, 5]) == [1, 3, 12]


class TestFeatureIdentity:
    def test_no_feature_names_configured_accepts_anything(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0]])
        grouper.set_feature_names(["whatever", "order"])  # no error

    def test_exact_match_accepted(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0], [0.0, 1.0]], feature_names=["a", "b"])
        grouper.set_feature_names(["a", "b"])  # no error

    def test_reordered_columns_rejected(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0], [0.0, 1.0]], feature_names=["a", "b"])
        with pytest.raises(ValueError, match="does not match"):
            grouper.set_feature_names(["b", "a"])

    def test_dropped_column_rejected(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0], [0.0, 1.0]], feature_names=["a", "b"])
        with pytest.raises(ValueError, match="does not match"):
            grouper.set_feature_names(["a"])


class TestDtypeDeviceMirroring:
    def test_numpy_in_numpy_out(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0]])
        X = np.array([[0.5]])
        labels = grouper.fit_predict(X)
        assert isinstance(labels, np.ndarray)

    def test_torch_cpu_in_torch_cpu_out(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0]])
        X = torch.tensor([[0.5]])
        labels = grouper.fit_predict(X)
        assert isinstance(labels, torch.Tensor)
        assert labels.device.type == "cpu"
        assert labels.dtype == torch.int64

    def test_torch_float64_in_still_int64_labels(self):
        grouper = HistogramClusterer(bin_edges=[[0.0, 1.0, 2.0]])
        X = torch.tensor([[0.5]], dtype=torch.float64)
        labels = grouper.fit_predict(X)
        assert labels.dtype == torch.int64


class TestDiagnostics:
    def test_resolved_params_reflects_construction(self):
        grouper = HistogramClusterer(
            bin_edges=[[0.0, 1.0, 2.0]], feature_names=["a"], boundary_mode="arithmetic"
        )
        grouper.fit_predict(np.array([[0.5]]))
        assert grouper.resolved_params_["bin_edges"] == [[0.0, 1.0, 2.0]]
        assert grouper.resolved_params_["feature_names"] == ["a"]
        assert grouper.resolved_params_["boundary_mode"] == "arithmetic"


class TestComplexityMeasuresParity:
    """Labels match Attractors.jl `GroupViaHistogram` / ComplexityMeasures `encode` exactly."""

    def test_fixture_comes_from_the_cited_package_versions(self):
        with ENCODE_FIXTURE.open() as f:
            packages = json.load(f)["generated_with"]["packages"]
        assert packages["Attractors"] == "1.38.4"
        assert packages["ComplexityMeasures"] == "3.9.0"

    @pytest.mark.parametrize("case", _load_encode_cases(), ids=lambda case: case["name"])
    def test_searchsorted_matches_precise_true(self, case: dict[str, Any]):
        grouper = HistogramClusterer(bin_edges=case["edges"], boundary_mode="searchsorted")
        labels = grouper.fit_predict(np.array(case["points"], dtype=np.float64))
        np.testing.assert_array_equal(labels, _zero_based(case["labels_precise_true"]))

    def test_arithmetic_matches_precise_false(self):
        case = _uniform_encode_case()
        # The equivalence holds for Julia ranges whose `step` equals the width
        # HistogramClusterer derives from the edges.
        assert all(case["step_equals_exact_width"])
        for edges, step in zip(case["edges"], case["steps"], strict=True):
            exact = float((Fraction(edges[-1]) - Fraction(edges[0])) / (len(edges) - 1))
            assert exact == step

        grouper = HistogramClusterer(bin_edges=case["edges"], boundary_mode="arithmetic")
        labels = grouper.fit_predict(np.array(case["points"], dtype=np.float64))
        np.testing.assert_array_equal(labels, _zero_based(case["labels_precise_false"]))

    def test_fixture_separates_the_two_lookups(self):
        # Guards the fixture itself: probes near edges must give the two lookups
        # different labels, including a value on the top edge that precise=false
        # places in the last bin.
        case = _uniform_encode_case()
        precise_false = np.asarray(case["labels_precise_false"])
        precise_true = np.asarray(case["labels_precise_true"])
        assert (precise_false != precise_true).any()
        points = np.asarray(case["points"])
        on_top_edge = (points == np.asarray([e[-1] for e in case["edges"]])).any(axis=1)
        assert (precise_false[on_top_edge] != -1).any()
        assert (precise_true[on_top_edge] == -1).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
class TestCudaMatchesCpu:
    @pytest.mark.parametrize("boundary_mode", BOUNDARY_MODES)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_cuda_labels_equal_cpu_labels_on_the_input_device(
        self, boundary_mode: BoundaryMode, dtype: torch.dtype
    ):
        case = _uniform_encode_case()
        generator = torch.Generator().manual_seed(0)
        lower = torch.tensor([e[0] for e in case["edges"]], dtype=torch.float64)
        upper = torch.tensor([e[-1] for e in case["edges"]], dtype=torch.float64)
        span = upper - lower
        random_points = (
            lower
            - 0.1 * span
            + 1.2
            * span
            * torch.rand((200_000, len(case["edges"])), generator=generator, dtype=torch.float64)
        )
        points = torch.cat([torch.tensor(case["points"], dtype=torch.float64), random_points])
        points[::997, 1] = float("nan")
        # Features and edges share `dtype`, so the kernel computes in that precision.
        X_cpu = points.to(dtype)
        edges = [torch.tensor(e, dtype=dtype).numpy() for e in case["edges"]]

        cpu_grouper = HistogramClusterer(bin_edges=edges, boundary_mode=boundary_mode)
        cuda_grouper = clone(cpu_grouper)
        cpu_labels = cpu_grouper.fit_predict(X_cpu)
        cuda_labels = cuda_grouper.fit_predict(X_cpu.to("cuda"))

        assert cuda_labels.device.type == "cuda"
        assert cuda_labels.dtype == torch.int64
        assert torch.equal(cuda_labels.cpu(), cpu_labels)
        assert (cpu_labels == -1).any()
        assert (cpu_labels != -1).any()
        assert cuda_grouper.n_bins_ == cpu_grouper.n_bins_
        assert cuda_grouper.strides_ == cpu_grouper.strides_
