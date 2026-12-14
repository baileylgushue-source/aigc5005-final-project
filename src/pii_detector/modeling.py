"""Model definitions and evaluation helpers for the PII detection project."""

from __future__ import annotations

import random

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn


class TorchMLP(nn.Module):
    """Small feed-forward network for TF-IDF text features."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(1)


class SklearnTextClassifier:
    """Common prediction interface for a vectorizer and sklearn estimator."""

    def __init__(self, vectorizer, estimator, threshold: float = 0.5):
        self.vectorizer = vectorizer
        self.estimator = estimator
        self.threshold = float(threshold)

    def predict_proba(self, texts) -> np.ndarray:
        return self.estimator.predict_proba(self.vectorizer.transform(texts))

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts)[:, 1] >= self.threshold).astype(int)


class TorchTextClassifier:
    """Pickle-friendly prediction wrapper used by the application handoff."""

    def __init__(self, vectorizer, model: TorchMLP, threshold: float = 0.5):
        self.vectorizer = vectorizer
        self.model = model.cpu().eval()
        self.threshold = float(threshold)

    def predict_proba(self, texts) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        return torch_predict_proba(self.model, matrix)

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts)[:, 1] >= self.threshold).astype(int)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_torch_mlp(
    train_matrix,
    train_labels,
    *,
    seed: int = 42,
    epochs: int = 5,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    hidden_size: int = 128,
    dropout: float = 0.25,
) -> TorchMLP:
    """Train on CPU in mini-batches to keep memory use bounded."""
    set_seed(seed)
    model = TorchMLP(
        train_matrix.shape[1],
        hidden_size=hidden_size,
        dropout=dropout,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    labels = torch.tensor(np.array(train_labels, copy=True), dtype=torch.float32)
    positive = max(float(labels.sum()), 1.0)
    negative = max(float(len(labels) - labels.sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negative / positive))

    # Keep the TF-IDF matrix sparse in memory; densify only each mini-batch.
    model.train()
    row_count = train_matrix.shape[0]
    for _ in range(epochs):
        order = torch.randperm(row_count).numpy()
        for start in range(0, row_count, batch_size):
            indices = order[start : start + batch_size]
            features = torch.as_tensor(
                train_matrix[indices].toarray(), dtype=torch.float32
            )
            targets = labels[indices]
            optimizer.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimizer.step()
    return model.eval()


def torch_predict_proba(model: TorchMLP, matrix) -> np.ndarray:
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, matrix.shape[0], 512):
            batch = torch.as_tensor(
                matrix[start : start + 512].toarray(), dtype=torch.float32
            )
            probabilities.extend(torch.sigmoid(model(batch)).numpy().tolist())
    positive = np.asarray(probabilities, dtype=float)
    return np.column_stack((1.0 - positive, positive))


def classification_metrics(y_true, probabilities, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "threshold": float(threshold),
    }
    if len(np.unique(y_true)) == 2:
        metrics["average_precision"] = float(
            average_precision_score(y_true, probabilities)
        )
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    else:
        metrics["average_precision"] = float("nan")
        metrics["roc_auc"] = float("nan")
    return metrics


def choose_threshold(y_true, probabilities, min_precision: float = 0.80) -> float:
    """Prefer maximum recall while meeting the project precision target."""
    precision, recall, thresholds = precision_recall_curve(
        np.asarray(y_true, dtype=int), np.asarray(probabilities, dtype=float)
    )
    if len(thresholds) == 0:
        return 0.5

    eligible = np.flatnonzero(precision[:-1] >= min_precision)
    if eligible.size:
        best = eligible[np.argmax(recall[:-1][eligible])]
        return float(thresholds[best])

    f1_values = (2 * precision[:-1] * recall[:-1]) / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.argmax(f1_values))])
