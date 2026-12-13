"""Register an optimized threshold as a new model version."""

import copy
import json

import numpy as np

import train
from optimize_threshold import evaluate
from pii_detector.data import clean_data, data_fingerprint, load_data
from pii_detector.features import get_features_target
from pii_detector.registry import load_model, save_model
from pii_detector.split import split_data
from pii_detector.threshold import optimize_threshold
from pii_detector.tracking import record_run


def register_optimized_model():
    settings = train.settings
    options = settings["threshold_optimization"]

    results = json.loads(
        (train.REPORTS / "final_results.json").read_text(encoding="utf-8")
    )

    original_version = results["model_version"]
    original_model = load_model(train.REGISTRY, original_version)

    print("Original model:", original_version)
    print("Original threshold:", original_model.threshold)

    if results["split_seed"] != train.SEED:
        raise ValueError("Split seed differs from original training.")

    print("\nLoading validation data...")

    cleaned = clean_data(load_data())

    training, validation, _ = split_data(cleaned, seed=train.SEED)

    expected = results["split_rows"]

    if len(training) != expected["train"] or len(validation) != expected["validation"]:
        raise ValueError("Data split sizes have changed.")

    fingerprint = data_fingerprint(training)

    expected_fingerprint = (
        "6dfe4730f314f20b99b376a9db494e80824005c57eef6ea9e71af7bc0dc75595"
    )

    if fingerprint != expected_fingerprint:
        raise ValueError("Training data fingerprint mismatch.")

    X_val, y_val = get_features_target(validation)
    y_val = np.asarray(y_val, dtype=int)

    scores = original_model.predict_proba(X_val)[:, 1]

    original_metrics = evaluate(
        y_val,
        scores,
        original_model.threshold,
        options["beta"],
    )

    for metric in ("precision", "recall", "f1"):
        if not np.isclose(
            original_metrics[metric],
            results["validation_metrics"][metric],
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError(f"Original validation {metric} was not reproduced.")

    threshold = optimize_threshold(
        y_val,
        scores,
        min_precision=options["min_precision"],
        min_recall=options["min_recall"],
        beta=options["beta"],
    )

    optimized_metrics = evaluate(
        y_val,
        scores,
        threshold,
        options["beta"],
    )

    if optimized_metrics["f_beta"] <= original_metrics["f_beta"]:
        raise ValueError("Optimization did not improve F-beta.")

    optimized_model = copy.deepcopy(original_model)
    optimized_model.threshold = threshold

    expected_predictions = (scores >= threshold).astype(int)

    if not np.array_equal(
        optimized_model.predict(X_val),
        expected_predictions,
    ):
        raise ValueError("Optimized predictions do not match.")

    experiment_settings = {
        **settings,
        "parent_model_version": original_version,
        "original_threshold": original_model.threshold,
        "decision_threshold": threshold,
        "selection_metric": "F-beta",
        "evaluation_split": "validation",
        "retrained": False,
    }

    approach = "TF-IDF + Logistic Regression (optimized threshold)"

    model_path = save_model(
        train.REGISTRY,
        optimized_model,
        approach=approach,
        threshold=threshold,
        settings=experiment_settings,
        training_data_fingerprint=fingerprint,
        validation_metrics=optimized_metrics,
        test_metrics=None,
    )

    new_version = model_path.parent.name

    print("\nVerifying registered model...")

    reloaded_model = load_model(
        train.REGISTRY,
        new_version,
    )

    if not np.array_equal(
        reloaded_model.predict(X_val),
        expected_predictions,
    ):
        raise ValueError("Registered model verification failed.")

    run_path = record_run(
        train.REPORTS,
        approach=approach,
        split="validation",
        settings=experiment_settings,
        training_data_fingerprint=fingerprint,
        metrics=optimized_metrics,
        artifact_path=model_path.relative_to(train.ROOT).as_posix(),
    )

    comparison = {
        "evaluation_split": "validation",
        "validation_rows": len(validation),
        "training_data_fingerprint": fingerprint,
        "original_version": original_version,
        "optimized_version": new_version,
        "optimization_settings": options,
        "original_metrics": original_metrics,
        "optimized_metrics": optimized_metrics,
        "test_evaluated": False,
        "retrained": False,
        "run_record": run_path.relative_to(train.ROOT).as_posix(),
    }

    comparison_path = train.REPORTS / f"threshold_comparison_{new_version}.json"

    comparison_path.write_text(
        json.dumps(comparison, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\nMODEL VERSION 2 REGISTERED")
    print("-" * 60)
    print("Version:", new_version)
    print("Threshold:", threshold)
    print("Precision:", optimized_metrics["precision"])
    print("Recall:", optimized_metrics["recall"])
    print("F1:", optimized_metrics["f1"])
    print("Accuracy:", optimized_metrics["accuracy"])
    print("False positives:", optimized_metrics["false_positives"])
    print("False negatives:", optimized_metrics["false_negatives"])
    print("\nModel:", model_path)
    print("Experiment:", run_path)
    print("Comparison:", comparison_path)
    print("\nModel verification passed.")
    print("Original version preserved.")
    print("Test set was not evaluated.")


if __name__ == "__main__":
    register_optimized_model()
