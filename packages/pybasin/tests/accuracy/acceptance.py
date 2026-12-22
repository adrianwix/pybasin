"""Pass criterion for label-level comparisons with a reference implementation."""

from test_support import ClassificationMetrics

MIN_MATTHEWS_CORRCOEF = 0.98
"""Lowest Matthews correlation coefficient accepted against the reference labels. 0.98 is
the maintainer's acceptance level; the measured values are 1.0 for the Hénon map and
0.9985 for the magnetic pendulum."""


def assert_labels_match_reference(metrics: ClassificationMetrics) -> None:
    """Assert that predicted labels agree with the reference labels to the accepted MCC.

    A single-class reference cannot show whether the grouping separates attractors: its
    MCC is 1 when the labels are identical and undefined (NaN) otherwise. Such a
    reference fails here with its own message instead of passing or failing on that
    value.

    :param metrics: Comparison of predicted labels with the reference labels.
    :raises AssertionError: If the reference has fewer than two classes or the MCC is
        below ``MIN_MATTHEWS_CORRCOEF``.
    """
    reference_classes = sum(1 for row in metrics.confusion_matrix if sum(row) > 0)
    assert reference_classes >= 2, (
        f"MCC needs at least two reference classes, got {reference_classes}: "
        f"{metrics.confusion_matrix}"
    )
    assert metrics.matthews_corrcoef >= MIN_MATTHEWS_CORRCOEF, (
        f"MCC {metrics.matthews_corrcoef:.4f} < {MIN_MATTHEWS_CORRCOEF}; "
        f"{metrics.mismatch_count} of {metrics.sample_count} labels differ, "
        f"macro F1 {metrics.macro_f1:.4f}, confusion matrix {metrics.confusion_matrix}"
    )
