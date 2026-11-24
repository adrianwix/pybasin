"""Label-for-label comparison of `PairwiseComparisonClusterer` with Attractors.jl.

The fixtures come from `generate_algorithmic_fixtures.jl`, run in the pinned
`_julia_project` (Attractors.jl v1.38.4; the exact versions are stored in the fixture's
`generated_with` entry). They cover threshold merging and splitting, order dependence,
continuous data with and without rescaling up to a few hundred groups, and point-set
features under the Hausdorff distance. The continuous and point-set cases run in float64
with the default block shape and with blocks of 1 and 7 rows, so new groups are founded at
the first, a middle and the last row of a block.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_support import julia_labels_to_pybasin

from pybasin.predictors import PairwiseComparisonClusterer, hausdorff_metric

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "pairwise_algorithmic_fixtures.json"

pytestmark = pytest.mark.skipif(
    not FIXTURES_PATH.exists(),
    reason=(
        "Julia fixtures not generated; run "
        "`julia --project=packages/pybasin/tests/accuracy/_julia_project "
        "packages/pybasin/tests/accuracy/pairwise/generate_algorithmic_fixtures.jl`"
    ),
)


BLOCK_SHAPES = [
    pytest.param(None, id="default-blocks"),
    pytest.param((1, 1 << 20), id="1-row-blocks"),
    pytest.param((7, 3), id="7-row-blocks-3-column-chunks"),
]


@pytest.fixture
def block_shape(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixes `(block_rows, column_chunk)` of every `PairwiseComparisonClusterer` fit."""
    shape: tuple[int, int] | None = request.param
    if shape is not None:

        def fixed_shape(
            _self: PairwiseComparisonClusterer, _working: torch.Tensor
        ) -> tuple[int, int]:
            return shape

        monkeypatch.setattr(PairwiseComparisonClusterer, "_block_shape", fixed_shape)


@pytest.fixture(scope="module")
def fixtures() -> dict[str, Any]:
    with open(FIXTURES_PATH) as f:
        return json.load(f)


def test_fixtures_come_from_attractors_1_38_4(fixtures: dict[str, Any]) -> None:
    assert fixtures["generated_with"]["packages"]["Attractors"] == "1.38.4"


class TestDumbMap:
    """`GroupViaPairwiseComparison()` defaults on an analytic 2D map."""

    def test_matches_julia_default_config(self, fixtures: dict[str, Any]) -> None:
        fx = fixtures["dumb_map"]
        X = torch.tensor(fx["features"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=fx["threshold"], rescale_features=fx["rescale_features"]
        )

        labels = np.asarray(clusterer.fit_predict(X))
        expected = julia_labels_to_pybasin(np.array(fx["labels_1based"]))
        np.testing.assert_array_equal(labels, expected)


class TestAggregationThreshold:
    """A higher threshold merges two already-identified attractors into one group."""

    def test_merge_threshold_produces_single_group(self, fixtures: dict[str, Any]) -> None:
        fx = fixtures["aggregation_threshold"]
        X = torch.tensor(fixtures["dumb_map"]["features"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=fx["threshold_merge"], rescale_features=False
        )

        labels = np.asarray(clusterer.fit_predict(X))
        expected = julia_labels_to_pybasin(np.array(fx["labels_merge_1based"]))
        np.testing.assert_array_equal(labels, expected)

    def test_separate_threshold_matches_unmerged_split(self, fixtures: dict[str, Any]) -> None:
        fx = fixtures["aggregation_threshold"]
        X = torch.tensor(fixtures["dumb_map"]["features"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=fx["threshold_separate"], rescale_features=False
        )

        labels = np.asarray(clusterer.fit_predict(X))
        expected = julia_labels_to_pybasin(np.array(fx["labels_separate_1based"]))
        np.testing.assert_array_equal(labels, expected)


class TestOrderPermutation:
    """Grouping is order-dependent: permuting the input row order can change which
    representative each point is compared against first."""

    def test_permuted_order_matches_julia(self, fixtures: dict[str, Any]) -> None:
        fx = fixtures["order_permutation"]
        base = fixtures["dumb_map"]
        perm = np.array(fx["permutation_1based"]) - 1
        X = torch.tensor(base["features"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=base["threshold"], rescale_features=base["rescale_features"]
        )

        labels_permuted = np.asarray(clusterer.fit_predict(X[perm]))
        expected_permuted = julia_labels_to_pybasin(np.array(fx["labels_permuted_1based"]))
        np.testing.assert_array_equal(labels_permuted, expected_permuted)


class TestToyChainOrder:
    """Minimal 3-point order-dependence example: [0.0, 0.9, 1.8] at threshold=1.0."""

    def test_original_and_permuted_order_each_match_julia(self, fixtures: dict[str, Any]) -> None:
        fx = fixtures["toy_chain_order"]
        perm = np.array(fx["permutation_1based"]) - 1
        X = torch.tensor(fx["values"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(threshold=fx["threshold"], rescale_features=False)

        labels_original = np.asarray(clusterer.fit_predict(X))
        expected_original = julia_labels_to_pybasin(np.array(fx["labels_original_1based"]))
        np.testing.assert_array_equal(labels_original, expected_original)

        labels_permuted = np.asarray(clusterer.fit_predict(X[perm]))
        expected_permuted = julia_labels_to_pybasin(np.array(fx["labels_permuted_1based"]))
        np.testing.assert_array_equal(labels_permuted, expected_permuted)


class TestContinuousUniform:
    """2000 continuous points with unequal column ranges, from a handful to a few hundred
    groups."""

    @pytest.mark.parametrize("block_shape", BLOCK_SHAPES, indirect=True)
    @pytest.mark.parametrize("case_index", range(6))
    @pytest.mark.usefixtures("block_shape")
    def test_matches_julia(self, fixtures: dict[str, Any], case_index: int) -> None:
        fx = fixtures["continuous_uniform"]
        case = fx["cases"][case_index]
        X = torch.tensor(fx["points"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=case["threshold"],
            rescale_features=case["rescale_features"],
        )

        labels = np.asarray(clusterer.fit_predict(X))

        np.testing.assert_array_equal(
            labels, julia_labels_to_pybasin(np.array(case["labels_1based"]))
        )
        assert clusterer.n_groups_ == case["n_groups"]

    def test_cases_span_hundreds_of_groups_and_rescaling(self, fixtures: dict[str, Any]) -> None:
        cases = fixtures["continuous_uniform"]["cases"]
        assert len(cases) == 6
        assert max(c["n_groups"] for c in cases) > 256
        assert {c["rescale_features"] for c in cases} == {True, False}


class TestHausdorffPointSets:
    """Point-set features grouped with `set_distance(A, B, Hausdorff())` in Julia and
    :func:`hausdorff_metric` here."""

    @pytest.mark.parametrize("block_shape", BLOCK_SHAPES, indirect=True)
    @pytest.mark.parametrize("case_index", [0, 1])
    @pytest.mark.usefixtures("block_shape")
    def test_matches_julia(self, fixtures: dict[str, Any], case_index: int) -> None:
        fx = fixtures["hausdorff_point_sets"]
        case = fx["cases"][case_index]
        X = torch.tensor(fx["point_sets"], dtype=torch.float64)
        clusterer = PairwiseComparisonClusterer(
            threshold=case["threshold"],
            metric=hausdorff_metric,
            rescale_features=False,
        )

        labels = np.asarray(clusterer.fit_predict(X))

        assert case["n_groups"] > 25
        np.testing.assert_array_equal(
            labels, julia_labels_to_pybasin(np.array(case["labels_1based"]))
        )
        assert clusterer.n_groups_ == case["n_groups"]
