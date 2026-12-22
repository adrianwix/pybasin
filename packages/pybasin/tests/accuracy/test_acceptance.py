import numpy as np
import pytest
from test_support import compute_classification_metrics

from accuracy.acceptance import MIN_MATTHEWS_CORRCOEF, assert_labels_match_reference


def test_identical_labels_pass() -> None:
    labels = np.array(["1", "1", "2", "2"])

    assert_labels_match_reference(compute_classification_metrics(labels, labels))


def test_mcc_below_threshold_fails_with_mismatch_count() -> None:
    y_true = np.array(["1"] * 10 + ["2"] * 10)
    y_pred = y_true.copy()
    y_pred[0] = "2"
    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics.matthews_corrcoef < MIN_MATTHEWS_CORRCOEF

    with pytest.raises(AssertionError, match="1 of 20 labels differ"):
        assert_labels_match_reference(metrics)


def test_single_class_reference_fails() -> None:
    labels = np.array(["1", "1", "1"])

    with pytest.raises(AssertionError, match="at least two reference classes"):
        assert_labels_match_reference(compute_classification_metrics(labels, labels))
