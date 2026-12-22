"""Classification and basin-fraction comparison metrics shared by every test suite that
compares pybasin's labels with stored or external reference labels (root
``tests/integration`` and each package's own ``tests/accuracy``).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from sklearn.metrics import (  # type: ignore[reportMissingTypeStubs]
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

FAMILY_ALPHA = 0.05
"""Family-wise false-alarm rate of the z-score checks in one test.

Every basin-fraction z-score a test asserts on belongs to one family, and
:func:`bonferroni_z_limit` splits this rate across that family, so a test that checks
many classes or parameter points is not more likely to fail by chance than a test that
checks one.
"""


def bonferroni_z_limit(comparison_count: int) -> float:
    """Two-sided Bonferroni critical z for ``comparison_count`` z-score checks.

    :param comparison_count: Number of z-scores the test asserts on together.
    :return: The z value whose two-sided tail probability is
        ``FAMILY_ALPHA / comparison_count``.
    :raises ValueError: If ``comparison_count`` is not positive.
    """
    if comparison_count < 1:
        raise ValueError(f"comparison_count must be positive, got {comparison_count}.")
    return NormalDist().inv_cdf(1.0 - FAMILY_ALPHA / (2.0 * comparison_count))


def sampling_errors(basin_fraction: float, sample_count: int) -> tuple[float, float]:
    """Binomial sampling errors of a basin-stability estimate.

    :param basin_fraction: Estimated basin fraction ``S_B``.
    :param sample_count: Number of initial conditions ``N`` behind the estimate.
    :return: ``(e_abs, e_rel)`` with ``e_abs = sqrt(S_B (1 - S_B) / N)`` and
        ``e_rel = 1 / sqrt(N S_B)``; ``e_rel`` is infinite when ``S_B`` is 0.
    """
    absolute_error = math.sqrt(basin_fraction * (1.0 - basin_fraction) / sample_count)
    relative_error = (
        1.0 / math.sqrt(sample_count * basin_fraction) if basin_fraction > 0.0 else math.inf
    )
    return absolute_error, relative_error


@dataclass
class ClassificationMetrics:
    """Classification metrics comparing predicted vs reference labels.

    :ivar f1_per_class: F1-score for each class label.
    :ivar macro_f1: Unweighted mean of the per-class F1 scores.
    :ivar matthews_corrcoef: Matthews correlation coefficient of the paired labels. It is
        1.0 whenever the two labelings are identical, including when both contain a
        single class. It is NaN when the labelings differ and one of them contains a
        single class, because the correlation is then undefined; the basin fractions
        and the mismatch count carry the evidence in that case.
    :ivar labels: Label order used by ``f1_per_class`` and ``confusion_matrix``.
    :ivar confusion_matrix: Counts with reference labels on rows and predicted labels on
        columns.
    :ivar sample_count: Number of paired samples compared.
    :ivar mismatch_count: Number of samples assigned different labels.
    :ivar mismatch_rate: Fraction of samples assigned different labels.
    """

    f1_per_class: dict[str, float]
    macro_f1: float
    matthews_corrcoef: float
    labels: list[str]
    confusion_matrix: list[list[int]]
    sample_count: int
    mismatch_count: int
    mismatch_rate: float

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serializable classification evidence."""
        return {
            "f1_per_class": self.f1_per_class,
            "macro_f1": self.macro_f1,
            "matthews_corrcoef": self.matthews_corrcoef,
            "labels": self.labels,
            "confusion_matrix": self.confusion_matrix,
            "sample_count": self.sample_count,
            "mismatch_count": self.mismatch_count,
            "mismatch_rate": self.mismatch_rate,
        }


@dataclass
class BasinFractionComparison:
    """Basin fraction of one class under paired reference and predicted labels.

    Both labelings classify the same initial conditions, so the counts below fully
    describe the comparison and every fraction, error and score is derived from them.

    :ivar label: Class label.
    :ivar sample_count: Number of paired initial conditions.
    :ivar actual_count: Samples the implementation under test assigned to ``label``.
    :ivar reference_count: Samples the reference assigned to ``label``.
    :ivar agreement_count: Samples both assigned to ``label``.
    """

    label: str
    sample_count: int
    actual_count: int
    reference_count: int
    agreement_count: int

    @property
    def actual_bs(self) -> float:
        """Basin fraction under the labels being tested."""
        return self.actual_count / self.sample_count

    @property
    def reference_bs(self) -> float:
        """Basin fraction under the reference labels."""
        return self.reference_count / self.sample_count

    @property
    def actual_e_abs(self) -> float:
        """Absolute binomial sampling error of ``actual_bs``."""
        return sampling_errors(self.actual_bs, self.sample_count)[0]

    @property
    def actual_e_rel(self) -> float:
        """Relative binomial sampling error of ``actual_bs``."""
        return sampling_errors(self.actual_bs, self.sample_count)[1]

    @property
    def reference_e_abs(self) -> float:
        """Absolute binomial sampling error of ``reference_bs``."""
        return sampling_errors(self.reference_bs, self.sample_count)[0]

    @property
    def reference_e_rel(self) -> float:
        """Relative binomial sampling error of ``reference_bs``."""
        return sampling_errors(self.reference_bs, self.sample_count)[1]

    @property
    def sampling_uncertainty_z_score(self) -> float:
        """Difference between the two fractions in paired standard errors.

        Both fractions come from the same initial conditions, so their difference is
        driven only by the discordant samples: ``b`` samples the reference assigns to
        this class and the implementation does not, and ``c`` samples the other way
        round. The difference ``(c - b) / N`` has the paired (McNemar) standard error
        ``sqrt(b + c - (c - b)^2 / N) / N``. A score above
        :func:`bonferroni_z_limit` means the disagreements shift the fraction in
        one direction more than random disagreement explains.
        """
        reference_only = self.reference_count - self.agreement_count
        actual_only = self.actual_count - self.agreement_count
        shift = actual_only - reference_only
        variance = reference_only + actual_only - shift * shift / self.sample_count
        return _z_score(abs(shift), math.sqrt(max(variance, 0.0)))

    def to_dict(self) -> dict[str, str | int | float]:
        """Return JSON-serializable basin-fraction evidence."""
        return {
            "label": self.label,
            "sample_count": self.sample_count,
            "actual_count": self.actual_count,
            "reference_count": self.reference_count,
            "agreement_count": self.agreement_count,
            "actual_bs": self.actual_bs,
            "actual_e_abs": self.actual_e_abs,
            "actual_e_rel": self.actual_e_rel,
            "reference_bs": self.reference_bs,
            "reference_e_abs": self.reference_e_abs,
            "reference_e_rel": self.reference_e_rel,
            "sampling_uncertainty_z_score": self.sampling_uncertainty_z_score,
        }


def _z_score(difference: float, standard_error: float) -> float:
    """Difference in standard errors.

    The paired standard error is zero only when no sample is discordant, or when every
    sample is discordant in the same direction, so a nonzero difference there is total
    disagreement and gets an infinite score.
    """
    if standard_error > 0:
        return difference / standard_error
    return math.inf if difference > 0 else 0.0


def _check_paired_lengths(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true has {len(y_true)} samples, y_pred has {len(y_pred)} "
            "samples. This indicates a bug in label extraction or sample processing."
        )


def compute_basin_fraction_comparisons(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[BasinFractionComparison]:
    """Compare per-class basin fractions of paired reference and predicted labels.

    :param y_true: Reference labels.
    :param y_pred: Predicted labels for the same initial conditions, in the same order.
    :return: One comparison per label present in either labeling, sorted by label.
    :raises ValueError: If ``y_true`` and ``y_pred`` have different lengths.
    """
    _check_paired_lengths(y_true, y_pred)
    true_labels = np.asarray(y_true)
    predicted_labels = np.asarray(y_pred)
    sample_count = len(true_labels)
    comparisons: list[BasinFractionComparison] = []
    for label in sorted(set(true_labels) | set(predicted_labels)):
        in_reference = true_labels == label
        in_actual = predicted_labels == label
        comparisons.append(
            BasinFractionComparison(
                label=str(label),
                sample_count=sample_count,
                actual_count=int(np.count_nonzero(in_actual)),
                reference_count=int(np.count_nonzero(in_reference)),
                agreement_count=int(np.count_nonzero(in_reference & in_actual)),
            )
        )
    return comparisons


def assert_basin_fractions_consistent(
    comparisons: Sequence[BasinFractionComparison], *, context: str
) -> None:
    """Assert that no class's paired fraction shift exceeds the family's z limit.

    All ``comparisons`` form one family for :func:`bonferroni_z_limit`, so pass every
    comparison a test asserts on in a single call.

    :param comparisons: Every paired basin-fraction comparison of one test.
    :param context: Human-readable context for the assertion message.
    :raises AssertionError: If any score exceeds the limit.
    """
    if not comparisons:
        return
    limit = bonferroni_z_limit(len(comparisons))
    failures = [
        f"label={comparison.label!r}: z={comparison.sampling_uncertainty_z_score:.2f} "
        f"(pybasin {comparison.actual_bs:.4f}, reference {comparison.reference_bs:.4f})"
        for comparison in comparisons
        if comparison.sampling_uncertainty_z_score > limit
    ]
    assert not failures, (
        f"Paired basin-fraction shift for {context} exceeds z <= {limit:.2f} "
        f"({len(comparisons)} comparisons, family alpha {FAMILY_ALPHA}):\n" + "\n".join(failures)
    )


def assert_basin_stability_matches(
    actual_bs: float,
    expected_bs: float,
    *,
    label: str,
    context: str,
    atol: float,
) -> None:
    """Assert that a basin stability value matches a stored reference value.

    :param actual_bs: Basin stability computed by the current run.
    :param expected_bs: Basin stability loaded from the stored reference.
    :param label: Attractor label being compared.
    :param context: Human-readable context for the assertion message.
    :param atol: Largest accepted absolute difference.
    :raises AssertionError: If the two values differ by more than ``atol``.
    """
    # A fraction is a ratio of sample counts that binary floating point does not hold
    # exactly, so a difference of exactly ``atol`` can come out a rounding error above it.
    assert abs(actual_bs - expected_bs) <= atol + 1e-12, (
        f"Basin stability mismatch for {context}, label='{label}': "
        f"expected {expected_bs:.12f}, got {actual_bs:.12f} (atol {atol:.3g})"
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> ClassificationMetrics:
    """Compute classification metrics between reference labels and predictions.

    Computes per-class and macro F1, MCC, the confusion matrix, and paired
    disagreement counts.

    :param y_true: Reference labels.
    :param y_pred: Predicted labels for the same initial conditions, in the same order.
    :return: ClassificationMetrics for the paired labels.
    :raises ValueError: If y_true and y_pred have different lengths.
    """
    _check_paired_lengths(y_true, y_pred)

    true_labels = np.asarray(y_true)
    predicted_labels = np.asarray(y_pred)
    labels = sorted(set(true_labels) | set(predicted_labels))

    f1_per_class_scores = np.asarray(
        f1_score(true_labels, predicted_labels, labels=labels, average=None, zero_division=0)
    )
    f1_per_class = {
        str(label): float(f1) for label, f1 in zip(labels, f1_per_class_scores, strict=True)
    }

    mismatch_count = int(np.count_nonzero(true_labels != predicted_labels))
    sample_count = len(true_labels)
    if mismatch_count == 0:
        mcc = 1.0
    elif len(set(true_labels)) < 2 or len(set(predicted_labels)) < 2:
        mcc = math.nan
    else:
        mcc = float(matthews_corrcoef(true_labels, predicted_labels))
    paired_confusion_matrix = confusion_matrix(true_labels, predicted_labels, labels=labels).astype(
        int
    )

    return ClassificationMetrics(
        f1_per_class=f1_per_class,
        macro_f1=float(np.mean(f1_per_class_scores)),
        matthews_corrcoef=mcc,
        labels=[str(label) for label in labels],
        confusion_matrix=paired_confusion_matrix.tolist(),
        sample_count=sample_count,
        mismatch_count=mismatch_count,
        mismatch_rate=mismatch_count / sample_count if sample_count else 0.0,
    )
