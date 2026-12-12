"""Train, compare, select, and evaluate PII detection models.

Run from the repository root: python train.py
The fixed Part 1 grouped split (seed 42) is reused. Test data is evaluated only
once, after selecting a model using validation data.
"""

from __future__ import annotations

import json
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

from pii_detector.data import clean_data, data_fingerprint, load_data  # noqa: E402
from pii_detector.features import get_features_target  # noqa: E402
from pii_detector.modeling import (  # noqa: E402
    SklearnTextClassifier,
    TorchTextClassifier,
    choose_threshold,
    classification_metrics,
    set_seed,
    torch_predict_proba,
    train_torch_mlp,
)
from pii_detector.split import split_data  # noqa: E402

with (ROOT / "configs" / "base.yaml").open(encoding="utf-8") as config_file:
    settings = yaml.safe_load(config_file)

REPORTS = ROOT / settings["paths"]["reports"]
MODELS = ROOT / settings["paths"]["models"]
SEED = settings["split"]["seed"]


def _metrics_for_estimator(estimator, train_x, train_y, val_x, val_y):
    estimator.fit(train_x, train_y)
    probabilities = estimator.predict_proba(val_x)[:, 1]
    threshold = choose_threshold(val_y, probabilities)
    return estimator, probabilities, threshold, classification_metrics(
        val_y, probabilities, threshold
    )


def run_training() -> dict:
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    print("Loading and cleaning AdvPIIBench...")
    cleaned = clean_data(load_data())
    print(f"Rows after cleaning: {len(cleaned):,}")
    print(f"Data fingerprint: {data_fingerprint(cleaned)}")

    train, validation, test = split_data(cleaned, seed=SEED)
    X_train, y_train = get_features_target(train)
    X_val, y_val = get_features_target(validation)
    X_test, y_test = get_features_target(test)
    y_train = np.asarray(y_train, dtype=int)
    y_val = np.asarray(y_val, dtype=int)
    y_test = np.asarray(y_test, dtype=int)

    # Word features are fitted on training text only to prevent vocabulary leakage.
    word_vectorizer = TfidfVectorizer(
        lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
        min_df=2, max_features=50_000, sublinear_tf=True,
    )
    train_word = word_vectorizer.fit_transform(X_train)
    val_word = word_vectorizer.transform(X_val)

    # Baseline 1: predict the most frequent class for every row.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(y_train), 1)), y_train)
    baseline_predictions = baseline.predict(np.zeros((len(y_val), 1)))
    baseline_probabilities = baseline_predictions.astype(float)
    baseline_metrics = classification_metrics(y_val, baseline_probabilities, 0.5)
    results = [{"model": "Majority-class baseline", **baseline_metrics}]

    # Approach 1: classical word-level TF-IDF + logistic regression.
    logistic, _, logistic_threshold, logistic_metrics = _metrics_for_estimator(
        LogisticRegression(
            max_iter=1000, class_weight="balanced", solver="liblinear",
            random_state=SEED,
        ), train_word, y_train, val_word, y_val,
    )
    results.append({"model": "TF-IDF + Logistic Regression", **logistic_metrics})

    # Approach 2: PyTorch MLP; three initialization seeds on the same fixed split.
    torch_runs = []
    torch_models = []
    for seed in (42, 43, 44):
        print(f"Training PyTorch MLP (seed={seed})...")
        model = train_torch_mlp(train_word, y_train, seed=seed)
        probabilities = torch_predict_proba(model, val_word)[:, 1]
        threshold = choose_threshold(y_val, probabilities)
        metrics = classification_metrics(y_val, probabilities, threshold)
        torch_runs.append(metrics)
        torch_models.append((model, threshold, metrics, seed))

    torch_summary = {}
    for metric in ("precision", "recall", "f1", "accuracy"):
        values = [run[metric] for run in torch_runs]
        torch_summary[f"{metric}_mean"] = float(np.mean(values))
        torch_summary[f"{metric}_std"] = float(np.std(values, ddof=1))
    results.append({"model": "PyTorch TF-IDF MLP (3 seeds)", **torch_summary})

    # Approach 3: character n-gram TF-IDF + scalable linear SGD classifier.
    char_vectorizer = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5), min_df=2,
        max_features=50_000, sublinear_tf=True,
    )
    train_char = char_vectorizer.fit_transform(X_train)
    val_char = char_vectorizer.transform(X_val)
    char_model, _, char_threshold, char_metrics = _metrics_for_estimator(
        SGDClassifier(
            loss="log_loss", max_iter=30, tol=1e-3,
            class_weight="balanced", random_state=SEED,
        ), train_char, y_train, val_char, y_val,
    )
    results.append({"model": "Character TF-IDF + SGD", **char_metrics})

    # The validation set selects the final model. The test set is not consulted.
    candidates = [
        ("TF-IDF + Logistic Regression", logistic_metrics["precision"],
         logistic_metrics["recall"], logistic_metrics["f1"],
         {"kind": "sklearn", "vectorizer": word_vectorizer,
          "estimator": logistic, "threshold": logistic_threshold}),
        ("Character TF-IDF + SGD", char_metrics["precision"],
         char_metrics["recall"], char_metrics["f1"],
         {"kind": "sklearn", "vectorizer": char_vectorizer,
          "estimator": char_model, "threshold": char_threshold}),
    ]
    best_torch = max(torch_models, key=lambda item: (item[2]["recall"], item[2]["f1"]))
    torch_model, torch_threshold, torch_metrics, torch_seed = best_torch
    candidates.append(("PyTorch TF-IDF MLP", torch_metrics["precision"],
                       torch_metrics["recall"], torch_metrics["f1"],
                       {"kind": "torch", "vectorizer": word_vectorizer,
                        "estimator": torch_model, "threshold": torch_threshold,
                        "seed": torch_seed}))

    eligible = [candidate for candidate in candidates if candidate[1] >= 0.80]
    pool = eligible if eligible else candidates
    selected = max(pool, key=lambda item: (item[2], item[3]))
    selected_name, _, _, _, artifact = selected
    candidate_metrics = {
        name: {"precision": precision, "recall": recall, "f1": f1}
        for name, precision, recall, f1, _ in candidates
    }
    selected_recall = selected[2]
    selected_f1 = selected[3]
    effective_ties = [
        name for name, precision, recall, f1, _ in candidates
        if name != selected_name
        and abs(recall - selected_recall) <= 0.01
        and abs(f1 - selected_f1) <= 0.01
    ]
    print(f"Validation-selected model: {selected_name}")
    print("Effectively tied models (within 0.01 recall and F1):", effective_ties)

    # One final evaluation of the selected model on the untouched test set.
    if artifact["kind"] == "torch":
        test_matrix = artifact["vectorizer"].transform(X_test)
        test_probabilities = torch_predict_proba(artifact["estimator"], test_matrix)[:, 1]
    else:
        test_matrix = artifact["vectorizer"].transform(X_test)
        test_probabilities = artifact["estimator"].predict_proba(test_matrix)[:, 1]
    test_metrics = classification_metrics(y_test, test_probabilities, artifact["threshold"])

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

    # Error analysis is performed on validation predictions, not test predictions.
    val_probabilities = (
        torch_predict_proba(artifact["estimator"], val_word)[:, 1]
        if artifact["kind"] == "torch"
        else artifact["estimator"].predict_proba(
            artifact["vectorizer"].transform(X_val)
        )[:, 1]
    )
    val_predictions = (val_probabilities >= artifact["threshold"]).astype(int)
    error_frame = pd.DataFrame({
        "text": np.asarray(X_val, dtype=str),
        "actual": y_val,
        "predicted": val_predictions,
        "pii_probability": val_probabilities,
    })
    error_frame["error_type"] = np.where(
        (error_frame.actual == 1) & (error_frame.predicted == 0), "false_negative",
        np.where((error_frame.actual == 0) & (error_frame.predicted == 1),
                 "false_positive", "correct"),
    )
    errors = error_frame[error_frame.error_type != "correct"].copy()
    errors["confidence_of_error"] = np.where(
        errors.error_type == "false_negative", 1 - errors.pii_probability,
        errors.pii_probability,
    )
    errors = errors.sort_values("confidence_of_error", ascending=False)
    # If fewer than ten mistakes exist, include the most uncertain correct rows
    # so the required review set still contains at least ten predictions.
    if len(errors) < 10:
        correct = error_frame[error_frame.error_type == "correct"].copy()
        correct["confidence_of_error"] = (
            correct.pii_probability - artifact["threshold"]
        ).abs()
        correct["review_reason"] = "closest_correct_prediction_to_threshold"
        errors["review_reason"] = "misclassified_prediction"
        worst_predictions = pd.concat(
            [errors, correct.sort_values("confidence_of_error").head(10 - len(errors))],
            ignore_index=True,
        )
    else:
        errors["review_reason"] = "misclassified_prediction"
        worst_predictions = errors.head(50)
    worst_predictions.head(50).to_csv(REPORTS / "error_analysis.csv", index=False)

    comparison = pd.DataFrame(results)
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    summary = {
        "dataset": "AdvPIIBench",
        "data_fingerprint": data_fingerprint(cleaned),
        "split_seed": SEED,
        "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
        "selected_model": selected_name,
        "selected_threshold": artifact["threshold"],
        "candidate_validation_metrics": candidate_metrics,
        "effectively_tied_models": effective_ties,
        "tie_definition": "within 0.01 absolute recall and F1 of the selected model",
        "validation_metrics": (
            best_torch[2]
            if selected_name == "PyTorch TF-IDF MLP"
            else next(
                {k: v for k, v in candidate.items() if k != "model"}
                for candidate in results if candidate["model"] == selected_name
            )
        ),
        "test_metrics": test_metrics,
        "torch_seed_spread": torch_summary,
        "error_analysis_split": "validation",
        "error_analysis_rows": int(len(worst_predictions.head(50))),
        "validation_error_counts": errors.error_type.value_counts().to_dict(),
        "model_path": str(model_path.relative_to(ROOT)),
    }
    (REPORTS / "final_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\nValidation comparison:")
    print(comparison.to_string(index=False))
    print("\nFinal test metrics:", json.dumps(test_metrics, indent=2))
    print(f"Saved model: {model_path}")
    print(f"Saved reports in: {REPORTS}")
    return summary


if __name__ == "__main__":
    run_training()
