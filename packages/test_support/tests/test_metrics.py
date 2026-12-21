import math

import numpy as np
import pytest
from test_support import (
    FAMILY_ALPHA,
    BasinFractionComparison,
    assert_basin_fractions_consistent,
    assert_basin_stability_matches,
    bonferroni_z_limit,
    compute_basin_fraction_comparisons,
    compute_classification_metrics,
    sampling_errors,
)


class TestClassificationMetrics:
    def test_matches_hand_computed_values(self) -> None:
        metrics = compute_classification_metrics(
            np.array(["a", "a", "b", "b"]), np.array(["a", "a", "b", "a"])
        )

        assert metrics.f1_per_class == pytest.approx({"a": 4 / 5, "b": 2 / 3})
        assert metrics.macro_f1 == pytest.approx((4 / 5 + 2 / 3) / 2)
        assert metrics.matthews_corrcoef == pytest.approx(2 / math.sqrt(12))
        assert metrics.labels == ["a", "b"]
        assert metrics.confusion_matrix == [[2, 0], [1, 1]]
        assert metrics.sample_count == 4
        assert metrics.mismatch_count == 1
        assert metrics.mismatch_rate == pytest.approx(1 / 4)

    def test_perfect_agreement(self) -> None:
        labels = np.array([0, 0, 1, 2])

        metrics = compute_classification_metrics(labels, labels)

        assert metrics.matthews_corrcoef == pytest.approx(1.0)
        assert metrics.macro_f1 == pytest.approx(1.0)
        assert metrics.mismatch_count == 0

    def test_identical_single_class_labelings_have_perfect_mcc(self) -> None:
        labels = np.array(["a", "a", "a"])

        metrics = compute_classification_metrics(labels, labels)

        assert metrics.matthews_corrcoef == 1.0

    @pytest.mark.parametrize(
        ("y_true", "y_pred"),
        [(["a", "a", "a"], ["a", "a", "b"]), (["a", "b", "b"], ["b", "b", "b"])],
    )
    def test_mcc_is_undefined_when_a_differing_labeling_has_one_class(
        self, y_true: list[str], y_pred: list[str]
    ) -> None:
        metrics = compute_classification_metrics(np.array(y_true), np.array(y_pred))

        assert math.isnan(metrics.matthews_corrcoef)
        assert metrics.mismatch_count == 1

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_classification_metrics(np.array([0, 1]), np.array([0]))


class TestSamplingErrors:
    def test_matches_binomial_formulas(self) -> None:
        e_abs, e_rel = sampling_errors(0.25, 100)

        assert e_abs == pytest.approx(math.sqrt(0.25 * 0.75 / 100))
        assert e_rel == pytest.approx(1 / math.sqrt(25))

    def test_empty_basin_has_infinite_relative_error(self) -> None:
        assert sampling_errors(0.0, 100) == (0.0, math.inf)


class TestBasinFractionComparisons:
    def test_matches_hand_computed_values(self) -> None:
        comparison = compute_basin_fraction_comparisons(
            np.array(["a", "a", "b", "b"]), np.array(["a", "a", "b", "a"])
        )[0]

        assert comparison == BasinFractionComparison(
            label="a", sample_count=4, actual_count=3, reference_count=2, agreement_count=2
        )
        assert comparison.actual_bs == pytest.approx(0.75)
        assert comparison.reference_bs == pytest.approx(0.5)
        assert comparison.actual_e_abs == pytest.approx(math.sqrt(0.75 * 0.25 / 4))
        assert comparison.reference_e_abs == pytest.approx(math.sqrt(0.5 * 0.5 / 4))
        assert comparison.actual_e_rel == pytest.approx(1 / math.sqrt(4 * 0.75))
        assert comparison.reference_e_rel == pytest.approx(1 / math.sqrt(4 * 0.5))

    def test_z_score_uses_paired_standard_error(self) -> None:
        # 10 000 paired samples; 139 reference "b" samples are predicted "a" and nothing
        # moves the other way. The paired standard error is sqrt(139 - 139^2/N) / N.
        y_true = np.array(["a"] * 5000 + ["b"] * 5000)
        y_pred = y_true.copy()
        y_pred[5000:5139] = "a"

        comparison = compute_basin_fraction_comparisons(y_true, y_pred)[0]

        assert comparison.sampling_uncertainty_z_score == pytest.approx(
            139 / math.sqrt(139 - 139**2 / 10_000)
        )
        assert comparison.sampling_uncertainty_z_score > 11.0

    def test_symmetric_disagreement_scores_zero(self) -> None:
        comparison = compute_basin_fraction_comparisons(
            np.array(["a", "b", "a", "b"]), np.array(["b", "a", "a", "b"])
        )[0]

        assert comparison.actual_bs == comparison.reference_bs
        assert comparison.sampling_uncertainty_z_score == 0.0

    def test_class_missing_from_predictions_has_infinite_relative_error(self) -> None:
        comparisons = compute_basin_fraction_comparisons(np.array(["a", "b"]), np.array(["a", "a"]))

        missing = next(c for c in comparisons if c.label == "b")
        assert missing.actual_bs == 0.0
        assert missing.actual_e_rel == math.inf

    def test_identical_labels_score_zero(self) -> None:
        labels = np.array(["a", "a", "a"])

        comparison = compute_basin_fraction_comparisons(labels, labels)[0]

        assert comparison.sampling_uncertainty_z_score == 0.0

    def test_total_disagreement_scores_infinite(self) -> None:
        comparisons = compute_basin_fraction_comparisons(
            np.array(["a", "a", "a"]), np.array(["b", "b", "b"])
        )

        assert [c.sampling_uncertainty_z_score for c in comparisons] == [math.inf, math.inf]

    def test_to_dict_contains_counts_and_derived_values(self) -> None:
        comparison = BasinFractionComparison(
            label="a", sample_count=4, actual_count=3, reference_count=2, agreement_count=2
        )

        record = comparison.to_dict()

        assert record["actual_bs"] == comparison.actual_bs
        assert record["reference_e_abs"] == comparison.reference_e_abs
        assert record["sampling_uncertainty_z_score"] == comparison.sampling_uncertainty_z_score
        assert record["agreement_count"] == 2

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="Length mismatch"):
            compute_basin_fraction_comparisons(np.array([0, 1]), np.array([0]))


class TestBonferroniZLimit:
    def test_single_comparison_is_the_two_sided_critical_value(self) -> None:
        assert FAMILY_ALPHA == 0.05
        assert bonferroni_z_limit(1) == pytest.approx(1.959964, abs=1e-6)

    def test_bonferroni_splits_alpha_across_the_family(self) -> None:
        assert bonferroni_z_limit(12) == pytest.approx(2.865260, abs=1e-6)

    def test_rejects_empty_family(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            bonferroni_z_limit(0)

    def test_assert_consistent_accepts_random_disagreement(self) -> None:
        comparisons = compute_basin_fraction_comparisons(
            np.array(["a", "b"] * 50), np.array(["b", "a"] + ["a", "b"] * 49)
        )

        assert_basin_fractions_consistent(comparisons, context="symmetric flips")

    def test_assert_consistent_rejects_one_sided_shift(self) -> None:
        y_true = np.array(["a"] * 500 + ["b"] * 500)
        y_pred = y_true.copy()
        y_pred[500:520] = "a"
        comparisons = compute_basin_fraction_comparisons(y_true, y_pred)

        with pytest.raises(AssertionError, match="one-sided shift"):
            assert_basin_fractions_consistent(comparisons, context="one-sided shift")


class TestAssertBasinStabilityMatches:
    def test_accepts_difference_within_atol(self) -> None:
        assert_basin_stability_matches(0.501, 0.5, label="a", context="case", atol=0.001)

    def test_rejects_difference_beyond_atol(self) -> None:
        with pytest.raises(AssertionError, match="label='a'"):
            assert_basin_stability_matches(0.502, 0.5, label="a", context="case", atol=0.001)


def test_basin_stability_difference_of_exactly_atol_passes() -> None:
    assert_basin_stability_matches(56 / 678, 57 / 678, label="A", context="test", atol=1 / 678)
