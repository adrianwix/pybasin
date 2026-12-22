"""Label matching for comparing groupings whose label numbers carry no meaning."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_labels_to_reference(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Renumber ``y_pred`` so that it agrees with ``y_true`` on as many samples as possible.

    Pairwise grouping numbers groups in order of first appearance. A single sample that
    founds a group in one implementation and joins one in the other shifts every later
    group number, although the grouping is otherwise the same. This one-to-one assignment
    (Hungarian algorithm on the contingency table) removes that numbering before scoring.
    A predicted label left without a reference partner keeps a label that is not in
    ``y_true``.

    :param y_true: Reference labels, shape ``(n,)``.
    :param y_pred: Predicted labels for the same samples in the same order, shape ``(n,)``.
    :return: ``y_pred`` renumbered into ``y_true``'s labels, as strings.
    """
    true_labels = np.asarray(y_true).astype(str)
    pred_labels = np.asarray(y_pred).astype(str)
    true_values = sorted(set(true_labels))
    pred_values = sorted(set(pred_labels))
    contingency = np.array([
        [np.count_nonzero((pred_labels == p) & (true_labels == t)) for t in true_values]
        for p in pred_values
    ])
    rows, cols = linear_sum_assignment(contingency, maximize=True)
    mapping = {pred_values[r]: true_values[c] for r, c in zip(rows, cols, strict=True)}
    for p in pred_values:
        if p not in mapping:
            mapping[p] = f"unmatched:{p}"
    return np.array([mapping[p] for p in pred_labels])
