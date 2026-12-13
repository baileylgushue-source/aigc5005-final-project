"""Tests for validation-based threshold optimization."""

import numpy as np
import pytest
from sklearn.metrics import precision_score, recall_score

from pii_detector.threshold import optimize_threshold


@pytest.mark.parametrize("beta", [0.5, 1.0, 1.5, 2.0])
def test_threshold_meets_targets(beta):
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.05, 0.10, 0.20, 0.70, 0.80, 0.95])

    threshold = optimize_threshold(
        labels,
        scores,
        min_precision=0.80,
        min_recall=0.95,
        beta=beta,
    )

    predictions = (scores >= threshold).astype(int)

    assert precision_score(labels, predictions) >= 0.80
    assert recall_score(labels, predictions) >= 0.95
    assert threshold == pytest.approx(0.70)


def test_threshold_is_reproducible():
    labels = [0, 0, 1, 1]
    scores = [0.10, 0.20, 0.70, 0.90]

    settings = {
        "min_precision": 0.80,
        "min_recall": 0.95,
        "beta": 1.5,
    }

    first = optimize_threshold(labels, scores, **settings)
    second = optimize_threshold(labels, scores, **settings)

    assert first == second


def test_impossible_targets_raise_error():
    labels = [0, 1, 0, 1]
    scores = [0.90, 0.10, 0.80, 0.20]

    with pytest.raises(ValueError, match="No threshold"):
        optimize_threshold(
            labels,
            scores,
            min_precision=1.0,
            min_recall=1.0,
            beta=1.5,
        )


@pytest.mark.parametrize("beta", [0, -1, np.nan, np.inf])
def test_invalid_beta_rejected(beta):
    with pytest.raises(ValueError, match="Beta"):
        optimize_threshold(
            [0, 1],
            [0.20, 0.80],
            min_precision=0.80,
            min_recall=0.95,
            beta=beta,
        )


@pytest.mark.parametrize(
    "scores",
    [
        [-0.1, 0.8],
        [0.2, 1.1],
        [0.2, np.nan],
        [0.2, np.inf],
    ],
)
def test_invalid_probabilities_rejected(scores):
    with pytest.raises(ValueError, match="Probabilities"):
        optimize_threshold(
            [0, 1],
            scores,
            min_precision=0.80,
            min_recall=0.95,
            beta=1.5,
        )


def test_higher_beta_can_prioritize_recall():
    labels = [1] * 9 + [0, 0, 1]
    scores = [0.90] * 9 + [0.60, 0.50, 0.40]

    settings = {
        "min_precision": 0.80,
        "min_recall": 0.80,
    }

    f1_threshold = optimize_threshold(labels, scores, beta=1.0, **settings)

    f2_threshold = optimize_threshold(labels, scores, beta=2.0, **settings)

    assert f1_threshold == pytest.approx(0.90)
    assert f2_threshold == pytest.approx(0.40)
