import numpy as np
import pytest

from sklearn.feature_extraction.text import TfidfVectorizer

from pii_detector.modeling import (
    TorchTextClassifier,
    classification_metrics,
    choose_threshold,
    train_torch_mlp,
)


@pytest.mark.parametrize(
    ("truth", "probabilities", "expected_recall"),
    [
        ([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2], 1.0),
        ([1, 1, 0, 0], [0.7, 0.4, 0.2, 0.1], 0.5),
    ],
)
def test_classification_metrics_recall(truth, probabilities, expected_recall):
    metrics = classification_metrics(truth, probabilities, threshold=0.5)
    assert metrics["recall"] == pytest.approx(expected_recall)
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0


def test_choose_threshold_returns_valid_probability_threshold():
    threshold = choose_threshold([1, 1, 0, 0], np.array([0.9, 0.7, 0.4, 0.1]))
    assert 0.0 <= threshold <= 1.0


def test_perfect_predictions_have_perfect_scores():
    metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_torch_model_predicts_binary_labels_and_valid_probabilities():
    texts = [
        "contact me at alex@example.com",
        "the weather is sunny today",
        "call 416-555-0199 for details",
        "I enjoy reading books",
    ]
    labels = np.array([1, 0, 1, 0])
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(texts)
    model = train_torch_mlp(matrix, labels, seed=7, epochs=2, batch_size=2)
    classifier = TorchTextClassifier(vectorizer, model, threshold=0.5)

    probabilities = classifier.predict_proba(texts)
    predictions = classifier.predict(texts)
    assert probabilities.shape == (4, 2)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert set(predictions).issubset({0, 1})


def test_torch_training_accepts_read_only_numpy_labels():
    texts = ["name is Alex", "sunny weather", "email alex@example.com", "blue sky"]
    labels = np.array([1, 0, 1, 0], dtype=np.int64)
    labels.setflags(write=False)
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(texts)
    model = train_torch_mlp(matrix, labels, seed=11, epochs=1, batch_size=2)
    classifier = TorchTextClassifier(vectorizer, model, threshold=0.5)
    probabilities = classifier.predict_proba(texts)
    assert probabilities.shape == (4, 2)
    assert np.all(np.isfinite(probabilities))
