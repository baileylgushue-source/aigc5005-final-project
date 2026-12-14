"""Train, compare, select, and evaluate PII detection models.

Run from the repository root: python train.py
The default configuration reuses the Part 1 grouped split with seed 42.
The test set is evaluated only after model selection on validation data.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pii_detector.data import clean_data, data_fingerprint, load_data
from pii_detector.features import get_features_target
from pii_detector.modeling import (
    SklearnTextClassifier,
    TorchTextClassifier,
    choose_threshold,
    classification_metrics,
    torch_predict_proba,
    train_torch_mlp,
)
from pii_detector.registry import save_model
from pii_detector.split import split_data
from pii_detector.tracking import record_run

config_path = ROOT / os.environ.get("PII_CONFIG", "configs/base.yaml")
with config_path.open(encoding="utf-8") as config_file:
    settings = yaml.safe_load(config_file)

REPORTS = ROOT / settings["paths"]["reports"]
MODELS = ROOT / settings["paths"]["models"]
REGISTRY = ROOT / settings["paths"]["registry"]
SEED = settings["split"]["seed"]


def _metrics_for_estimator(estimator, train_x, train_y, val_x, val_y):
    estimator.fit(train_x, train_y)
    probabilities = estimator.predict_proba(val_x)[:, 1]
    threshold = choose_threshold(val_y, probabilities)
    return (
        estimator,
        probabilities,
        threshold,
        classification_metrics(val_y, probabilities, threshold),
    )


def run_training() -> dict:
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    print("Loading and cleaning AdvPIIBench...")
    cleaned = clean_data(load_data())
    print(f"Rows after cleaning: {len(cleaned):,}")
    print(f"Data fingerprint: {data_fingerprint(cleaned)}")

    train, validation, test = split_data(cleaned, seed=SEED)
    training_fingerprint = data_fingerprint(train)

    def log_experiment(
        approach,
        metrics,
        threshold,
        *,
        seed=None,
        split="validation",
        artifact_path=None,
    ):
        record_run(
            REPORTS,
            approach=approach,
            split=split,
            settings={
                **settings,
                "decision_threshold": float(threshold),
                "initialization_seed": seed,
            },
            training_data_fingerprint=training_fingerprint,
            metrics=metrics,
            artifact_path=artifact_path,
        )

    X_train, y_train = get_features_target(train)
    X_val, y_val = get_features_target(validation)
    X_test, y_test = get_features_target(test)
    y_train = np.asarray(y_train, dtype=int)
    y_val = np.asarray(y_val, dtype=int)
    y_test = np.asarray(y_test, dtype=int)

    model_settings = settings["models"]
    torch_settings = settings["torch"]
    selection_settings = settings["model_selection"]
    word_options = dict(model_settings["word_tfidf"])
    word_options["ngram_range"] = tuple(word_options["ngram_range"])
    char_options = dict(model_settings["char_tfidf"])
    char_options["ngram_range"] = tuple(char_options["ngram_range"])

    # Fit the word vocabulary on training text only.
    word_vectorizer = TfidfVectorizer(**word_options)
    train_word = word_vectorizer.fit_transform(X_train)
    val_word = word_vectorizer.transform(X_val)

    # Baseline: predict the most frequent training class for every row.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_predictions = baseline.predict(np.zeros((len(y_val), 1)))
    baseline_probabilities = baseline_predictions.astype(float)
    baseline_metrics = classification_metrics(y_val, baseline_probabilities, 0.5)
    results = [{"model": "Majority-class baseline", **baseline_metrics}]
    log_experiment("Majority-class baseline", baseline_metrics, 0.5)

    # Approach 1: word TF-IDF with logistic regression.
    logistic, _, logistic_threshold, logistic_metrics = _metrics_for_estimator(
        LogisticRegression(**model_settings["logistic_regression"], random_state=SEED),
        train_word,
        y_train,
        val_word,
        y_val,
    )
    results.append({"model": "TF-IDF + Logistic Regression", **logistic_metrics})
    log_experiment("TF-IDF + Logistic Regression", logistic_metrics, logistic_threshold)

    # Approach 2: PyTorch MLP with multiple seeds on the same split.
    torch_runs = []
    torch_models = []
    for seed in model_settings["torch_seeds"]:
        print(f"Training PyTorch MLP (seed={seed})...")
        model = train_torch_mlp(
            train_word,
            y_train,
            seed=seed,
            epochs=torch_settings["epochs"],
            batch_size=torch_settings["batch_size"],
            learning_rate=torch_settings["learning_rate"],
            hidden_size=torch_settings["hidden_layer_size"],
            dropout=torch_settings["dropout"],
        )
        probabilities = torch_predict_proba(model, val_word)[:, 1]
        threshold = choose_threshold(y_val, probabilities)
        metrics = classification_metrics(y_val, probabilities, threshold)
        log_experiment("PyTorch TF-IDF MLP", metrics, threshold, seed=seed)
        torch_runs.append(metrics)
        torch_models.append((model, threshold, metrics, seed))

    torch_summary = {}
    for metric in ("precision", "recall", "f1", "accuracy"):
        values = [run[metric] for run in torch_runs]
        torch_summary[f"{metric}_mean"] = float(np.mean(values))
        torch_summary[f"{metric}_std"] = float(np.std(values, ddof=1))
    results.append(
        {"model": f"PyTorch TF-IDF MLP ({len(torch_runs)} seeds)", **torch_summary}
    )

    # Approach 3: character TF-IDF with a linear SGD classifier.
    char_vectorizer = TfidfVectorizer(**char_options)
    train_char = char_vectorizer.fit_transform(X_train)
    val_char = char_vectorizer.transform(X_val)
    char_model, _, char_threshold, char_metrics = _metrics_for_estimator(
        SGDClassifier(**model_settings["sgd"], random_state=SEED),
        train_char,
        y_train,
        val_char,
        y_val,
    )
    results.append({"model": "Character TF-IDF + SGD", **char_metrics})
    log_experiment("Character TF-IDF + SGD", char_metrics, char_threshold)

    # Select the final model using validation metrics.
    candidates = [
        (
            "TF-IDF + Logistic Regression",
            logistic_metrics["precision"],
            logistic_metrics["recall"],
            logistic_metrics["f1"],
            {
                "kind": "sklearn",
                "vectorizer": word_vectorizer,
                "estimator": logistic,
                "threshold": logistic_threshold,
            },
        ),
        (
            "Character TF-IDF + SGD",
            char_metrics["precision"],
            char_metrics["recall"],
            char_metrics["f1"],
            {
                "kind": "sklearn",
                "vectorizer": char_vectorizer,
                "estimator": char_model,
                "threshold": char_threshold,
            },
        ),
    ]
    best_torch = max(torch_models, key=lambda item: (item[2]["recall"], item[2]["f1"]))
    torch_model, torch_threshold, torch_metrics, torch_seed = best_torch
    candidates.append(
        (
            "PyTorch TF-IDF MLP",
            torch_metrics["precision"],
            torch_metrics["recall"],
            torch_metrics["f1"],
            {
                "kind": "torch",
                "vectorizer": word_vectorizer,
                "estimator": torch_model,
                "threshold": torch_threshold,
                "seed": torch_seed,
            },
        )
    )

    min_precision = selection_settings["min_precision"]
    tie_tolerance = selection_settings["tie_tolerance"]

    eligible = [candidate for candidate in candidates if candidate[1] >= min_precision]
    pool = eligible if eligible else candidates
    selected = max(pool, key=lambda item: (item[2], item[3]))
    selected_name, _, selected_recall, selected_f1, artifact = selected

    candidate_metrics = {
        name: {"precision": precision, "recall": recall, "f1": f1}
        for name, precision, recall, f1, _ in candidates
    }
    effective_ties = [
        name
        for name, _, recall, f1, _ in candidates
        if name != selected_name
        and abs(recall - selected_recall) <= tie_tolerance
        and abs(f1 - selected_f1) <= tie_tolerance
    ]
    print(f"Validation-selected model: {selected_name}")
    print("Effectively tied models (within 0.01 recall and F1):", effective_ties)

    # Evaluate the selected model once on the held-out test set.
    test_matrix = artifact["vectorizer"].transform(X_test)
    if artifact["kind"] == "torch":
        test_probabilities = torch_predict_proba(artifact["estimator"], test_matrix)[
            :, 1
        ]
    else:
        test_probabilities = artifact["estimator"].predict_proba(test_matrix)[:, 1]
    test_metrics = classification_metrics(
        y_test, test_probabilities, artifact["threshold"]
    )

    if artifact["kind"] == "torch":
        final_model = TorchTextClassifier(
            artifact["vectorizer"], artifact["estimator"], artifact["threshold"]
        )
    else:
        final_model = SklearnTextClassifier(
            artifact["vectorizer"], artifact["estimator"], artifact["threshold"]
        )

    model_path = MODELS / "final_model.joblib"
    joblib.dump(final_model, model_path)
    registered_model_path = save_model(
        REGISTRY,
        final_model,
        approach=selected_name,
        threshold=float(artifact["threshold"]),
        settings={**settings, "initialization_seed": artifact.get("seed")},
        training_data_fingerprint=training_fingerprint,
        validation_metrics=candidate_metrics[selected_name],
        test_metrics=test_metrics,
    )
    log_experiment(
        selected_name,
        test_metrics,
        artifact["threshold"],
        seed=artifact.get("seed"),
        split="test",
        artifact_path=str(registered_model_path.relative_to(ROOT)),
    )

    # Analyze errors on the validation set.
    val_probabilities = (
        torch_predict_proba(artifact["estimator"], val_word)[:, 1]
        if artifact["kind"] == "torch"
        else artifact["estimator"].predict_proba(
            artifact["vectorizer"].transform(X_val)
        )[:, 1]
    )
    val_predictions = (val_probabilities >= artifact["threshold"]).astype(int)
    error_frame = pd.DataFrame(
        {
            "text": np.asarray(X_val, dtype=str),
            "actual": y_val,
            "predicted": val_predictions,
            "pii_probability": val_probabilities,
        }
    )
    error_frame["error_type"] = np.where(
        (error_frame.actual == 1) & (error_frame.predicted == 0),
        "false_negative",
        np.where(
            (error_frame.actual == 0) & (error_frame.predicted == 1),
            "false_positive",
            "correct",
        ),
    )
    errors = error_frame[error_frame.error_type != "correct"].copy()
    errors["confidence_of_error"] = np.where(
        errors.error_type == "false_negative",
        1 - errors.pii_probability,
        errors.pii_probability,
    )
    errors = errors.sort_values("confidence_of_error", ascending=False)

    # If there are fewer than ten errors, fill the review set with the
    # correct predictions closest to the decision threshold.
    errors["review_reason"] = "misclassified_prediction"
    if len(errors) < 10:
        correct = error_frame[error_frame.error_type == "correct"].copy()
        correct["confidence_of_error"] = (
            correct.pii_probability - artifact["threshold"]
        ).abs()
        correct["review_reason"] = "closest_correct_prediction_to_threshold"
        worst_predictions = pd.concat(
            [errors, correct.sort_values("confidence_of_error").head(10 - len(errors))],
            ignore_index=True,
        )
    else:
        worst_predictions = errors.head(50)
    worst_predictions.to_csv(REPORTS / "error_analysis.csv", index=False)

    comparison = pd.DataFrame(results)
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    summary = {
        "dataset": "AdvPIIBench",
        "data_fingerprint": data_fingerprint(cleaned),
        "training_data_fingerprint": training_fingerprint,
        "split_seed": SEED,
        "split_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "selected_model": selected_name,
        "selected_threshold": artifact["threshold"],
        "candidate_validation_metrics": candidate_metrics,
        "effectively_tied_models": effective_ties,
        "tie_definition": "within 0.01 absolute recall and F1 of the selected model",
        "validation_metrics": (
            best_torch[2]
            if selected_name == "PyTorch TF-IDF MLP"
            else next(
                {key: value for key, value in candidate.items() if key != "model"}
                for candidate in results
                if candidate["model"] == selected_name
            )
        ),
        "test_metrics": test_metrics,
        "torch_seed_spread": torch_summary,
        "error_analysis_split": "validation",
        "error_analysis_rows": len(worst_predictions),
        "validation_error_counts": errors.error_type.value_counts().to_dict(),
        "model_path": str(registered_model_path.relative_to(ROOT)),
        "model_version": registered_model_path.parent.name,
    }
    (REPORTS / "final_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nValidation comparison:")
    print(comparison.to_string(index=False))
    print("\nFinal test metrics:", json.dumps(test_metrics, indent=2))
    print(f"Saved model version: {registered_model_path}")
    print(f"Saved reports in: {REPORTS}")
    return summary


if __name__ == "__main__":
    run_training()
