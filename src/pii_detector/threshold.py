"""Select a decision threshold using validation predictions."""

import numpy as np
from sklearn.metrics import precision_recall_curve


def optimize_threshold(
    y_true,
    probabilities,
    *,
    min_precision: float,
    min_recall: float,
    beta: float,
) -> float:
    """Maximize F-beta while satisfying precision and recall targets."""

    if not 0 <= min_precision <= 1:
        raise ValueError("Minimum precision must be between 0 and 1.")

    if not 0 <= min_recall <= 1:
        raise ValueError("Minimum recall must be between 0 and 1.")

    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("Beta must be positive and finite.")

    labels = np.asarray(y_true)
    scores = np.asarray(probabilities, dtype=float)

    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(labels) != len(scores) or len(labels) == 0:
        raise ValueError("Inputs must have the same non-zero length.")

    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Both binary classes must be present.")

    if not np.all(np.isfinite(scores)):
        raise ValueError("Probabilities must be finite.")

    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probabilities must be between 0 and 1.")

    precision, recall, thresholds = precision_recall_curve(labels, scores)

    precision = precision[:-1]
    recall = recall[:-1]

    eligible = np.flatnonzero((precision >= min_precision) & (recall >= min_recall))

    if eligible.size == 0:
        raise ValueError("No threshold satisfies both validation targets.")

    beta_squared = beta**2

    f_beta = (
        (1 + beta_squared)
        * precision
        * recall
        / np.maximum(beta_squared * precision + recall, 1e-12)
    )

    # Prefer higher recall when F-beta scores are tied.
    best = max(
        eligible,
        key=lambda i: (f_beta[i], recall[i], precision[i]),
    )

    return float(thresholds[best])
